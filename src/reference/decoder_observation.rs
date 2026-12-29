//! Optional observations taken between the isolated sparse decoders and
//! the exporter. Every frame obeys the original bounded transfer size.
use super::request::CaptureMode;
use super::trace_comparison::capture;
use super::trace_part::TracePart;
use super::trace_set::TraceSet;
use super::trace_set::finite;
use crate::json::Node;
use crate::model::DecodeReport;
use eyre::Result;
use eyre::WrapErr;
use eyre::bail;
use eyre::ensure;
use facet_value::Value;
use std::path::Path;
use teamy_cancellation::CancellationScope;

pub(super) const NAMES: [&str; 25] = [
    "guide-0",
    "guide-1",
    "guide-2",
    "guide-3",
    "cells",
    "vertex-0",
    "vertex-1",
    "vertex-2",
    "vertex-3",
    "triangle-0",
    "triangle-1",
    "triangle-2",
    "triangle-3",
    "triangle-4",
    "triangle-5",
    "triangle-6",
    "triangle-7",
    "material-0",
    "material-1",
    "material-2",
    "material-3",
    "material-4",
    "material-5",
    "material-6",
    "material-7",
];
const LIMITS: [usize; 4] = [32_768, 131_072, 524_288, 1_572_864];
const CELLS: usize = DecodeReport::MAX_OUTPUT_CELLS;
const TRIANGLES: usize = DecodeReport::MAX_RAW_TRIANGLES;

pub(super) fn check_page(
    part: &TracePart,
    bytes: &[u8],
    index: usize,
    cancel: &CancellationScope,
) -> Result<()> {
    let (limit, columns, kind) = match index {
        0..=3 => (LIMITS[index], 1, "torch.uint8"),
        4 => (CELLS, 1, "torch.int32"),
        5..=8 => (CELLS / 4, 3, "torch.float32"),
        9..=16 => (TRIANGLES / 8, 3, "torch.int32"),
        17..=24 => (CELLS / 8, 6, "materials"),
        _ => {
            bail!("Unexpected decoder frame");
        }
    };
    let rows = part.shape.first().copied().unwrap_or(0);
    let dtype = if kind == "materials" {
        matches!(
            part.dtype.as_str(),
            "torch.float16" | "torch.bfloat16" | "torch.float32"
        )
    } else {
        part.dtype == kind
    };
    let shape = if columns == 1 {
        part.shape == [rows]
    } else {
        part.shape == [rows, columns]
    };
    let stride = if index < 4 { 1 } else { 4 * columns };
    ensure!(
        (1..=limit).contains(&rows)
            && dtype
            && shape
            && rows * stride == part.size
            && part.size == bytes.len(),
        "Wrong dimensions or type in {}",
        part.name
    );
    if matches!(index,5..=8|17..=24) {
        finite(bytes, cancel)?;
    }
    Ok(())
}

fn check_order(
    mask: &[u8],
    guides: [&[u8]; 4],
    packed: &[u8],
    cancel: &CancellationScope,
) -> Result<usize> {
    ensure!(
        mask.len() == 64 * 64 * 64 && mask.iter().all(|&v| v <= 1),
        "Invalid decoder root coordinates"
    );
    let mut roots = Vec::new();
    for (index, &bit) in mask.iter().enumerate() {
        if bit != 0 {
            let slot = u32::try_from(index)?;
            roots.push(((slot >> 12) << 20) | (((slot >> 6) & 63) << 10) | (slot & 63));
        }
    }
    for (level, mask) in guides.into_iter().enumerate() {
        cancel.bail_if_cancelled()?;
        ensure!(
            !mask.is_empty() && mask.len() <= LIMITS[level] && roots.len() == mask.len(),
            "Mismatched subdivision rows at level {level}"
        );
        let count: usize = mask.iter().map(|v| v.count_ones() as usize).sum();
        let limit = LIMITS.get(level + 1).copied().unwrap_or(CELLS);
        ensure!(
            (1..=limit).contains(&count),
            "Decoder subdivision exceeds level {level} budget"
        );
        let mut next = Vec::with_capacity(count);
        for (row, (&parent, &flags)) in roots.iter().zip(mask).enumerate() {
            if row % 16384 == 0 {
                cancel.bail_if_cancelled()?;
            }
            // Three ten-bit coordinates, ordered x, y, z. In a child
            // ordinal the x bit varies fastest.
            for child in 0_u32..8 {
                if flags & (1 << child) != 0 {
                    let offset = ((child & 1) << 20) | ((child & 2) << 9) | (child >> 2);
                    next.push((parent << 1) | offset);
                }
            }
        }
        roots = next;
    }
    ensure!(
        roots.len() * 4 == packed.len(),
        "Wrong number of decoder coordinates"
    );
    for (row, (&position, &word)) in roots.iter().zip(packed.as_chunks::<4>().0).enumerate() {
        if row % 65536 == 0 {
            cancel.bail_if_cancelled()?;
        }
        ensure!(
            position == u32::from_le_bytes(word),
            "Decoder material order differs at cell {row}"
        );
    }
    Ok(roots.len())
}

fn page_rows(data: &TraceSet, start: usize, pages: usize) -> Result<usize> {
    let count = (start..start + pages)
        .map(|i| data.part(i).shape[0])
        .sum::<usize>();
    for index in 0..pages {
        let page = data.part(start + index);
        ensure!(
            page.dtype == data.part(start).dtype
                && page.shape[0] == count / pages + usize::from(index < count % pages),
            "Inconsistent decoder page {}",
            page.name
        );
    }
    Ok(count)
}

pub(super) fn check_layout(data: &TraceSet, cancel: &CancellationScope) -> Result<()> {
    let count = check_order(
        data.bytes(5),
        [8, 9, 10, 11].map(|index| data.bytes(index)),
        data.bytes(12),
        cancel,
    )?;
    let triangles = page_rows(data, 17, 8)?;
    ensure!(
        page_rows(data, 13, 4)? == count
            && page_rows(data, 25, 8)? == count
            && triangles.is_multiple_of(2),
        "Misaligned decoder geometry and materials"
    );
    let end = u32::try_from(count)?;
    for page in 17..25 {
        for block in data.bytes(page).as_chunks::<4>().0.chunks(65536) {
            cancel.bail_if_cancelled()?;
            ensure!(
                block.iter().all(|&word| u32::from_le_bytes(word) < end),
                "Invalid decoder vertex index"
            );
        }
    }
    Ok(())
}

pub(crate) struct DecoderObservation {
    pub(crate) torch_version: String,
    pub(crate) mask: String,
    pub(crate) shape: String,
    pub(crate) texture: String,
    pub(crate) levels: [Vec<u8>; 4],
    pub(crate) positions: Vec<u8>,
    pub(crate) faces: Vec<u8>,
    pub(crate) materials: Vec<u8>,
}

impl DecoderObservation {
    pub(crate) fn read(
        root: &Path,
        shape: &DecodeReport,
        paint: &DecodeReport,
        cancel: &CancellationScope,
    ) -> Result<Self> {
        let (_, data) = capture(root, cancel)?;
        ensure!(
            data.mode == CaptureMode::Decoders,
            "Use a synthetic capture with --capture decoders"
        );
        let weights: Value = facet_json::from_str(include_str!("../../reference/weights.json"))?;
        for (name, report) in [("shape", shape), ("texture", paint)] {
            ensure!(
                weights.field(name)?.field("sha256")?.string()? == report.weights.expected_sha256,
                "Mismatched {name} decoder weights"
            );
        }
        let join = |start: usize, pages: usize| -> Result<Vec<u8>> {
            let mut output = Vec::new();
            let size: usize = (start..start + pages).map(|i| data.bytes(i).len()).sum();
            output
                .try_reserve_exact(size)
                .wrap_err("Insufficient memory for diagnostic pages")?;
            for i in start..start + pages {
                cancel.bail_if_cancelled()?;
                output.extend_from_slice(data.bytes(i));
            }
            Ok(output)
        };
        Ok(Self {
            torch_version: data.part(8).torch_version.clone(),
            mask: data.part(5).sha256.clone(),
            shape: data.part(6).sha256.clone(),
            texture: data.part(7).sha256.clone(),
            levels: [8, 9, 10, 11].map(|i| data.bytes(i).to_vec()),
            positions: join(13, 4)?,
            faces: join(17, 8)?,
            materials: join(25, 8)?,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use teamy_cancellation::CancellationToken;
    #[test]
    fn validates_the_material_cell_order_in_model_space() -> Result<()> {
        CancellationToken::new().with_scope(|cancel| -> Result<()> {
            let mut root = vec![0; 64 * 64 * 64];
            root[0] = 1;
            let masks: [&[u8]; 4] = [&[1], &[1], &[1], &[255]];
            let cells = [
                0_u32, 1_048_576, 1024, 1_049_600, 1, 1_048_577, 1025, 1_049_601,
            ];
            let mut packed: Vec<_> = cells.into_iter().flat_map(u32::to_le_bytes).collect();
            assert_eq!(check_order(&root, masks, &packed, &cancel)?, 8);
            packed.swap(0, 16);
            let _ = check_order(&root, masks, &packed, &cancel).expect_err("swapped cells");
            packed.swap(0, 16);
            root[1] = 1;
            let _ = check_order(&root, masks, &packed, &cancel).expect_err("wrong guide size");
            root[1] = 0;
            cancel.request_cancel("test");
            let _ = check_order(&root, masks, &packed, &cancel).expect_err("cancelled");
            Ok(())
        })
    }
    #[test]
    fn page_width_and_finiteness_are_checked() -> Result<()> {
        CancellationToken::new().with_scope(|cancel| -> Result<()> {
            let mut row = TracePart {
                name: NAMES[17].to_owned(),
                shape: vec![1, 6],
                size: 24,
                dtype: "torch.bfloat16".to_owned(),
                sha256: "0".repeat(64),
                torch_version: "2.11.0+cu128".to_owned(),
            };
            let mut bytes = [0_u8; 24];
            check_page(&row, &bytes, 17, &cancel)?;
            bytes[..4].copy_from_slice(&f32::NAN.to_le_bytes());
            let _ = check_page(&row, &bytes, 17, &cancel).expect_err("nonfinite");
            row.shape = vec![6];
            let _ = check_page(&row, &[0; 24], 17, &cancel).expect_err("rank");
            Ok(())
        })
    }
}
