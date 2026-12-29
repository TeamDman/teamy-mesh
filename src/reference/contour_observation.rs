//! Fixed synthetic 128-grid observations. All integer words travel
//! as little-endian nonnegative int32 and fit the corresponding arrays.
use super::request::CaptureMode;
use super::solid_observation::SolidObservation;
use super::trace_comparison::capture;
use super::trace_comparison::capture_with_source;
use super::trace_part::TracePart;
use super::trace_set::TraceSet;
use eyre::Result;
use eyre::ensure;
use eyre::eyre;
use std::array::from_fn;
use std::path::Path;
use teamy_cancellation::CancellationScope;

pub(super) const NAMES: [&str; 12] = [
    "contour-frame",
    "contour-voxels",
    "contour-corners",
    "contour-distance",
    "dual-points",
    "dual-indices",
    "split-points",
    "split-indices",
    "remesh-points",
    "remesh-indices",
    "reduced-points",
    "reduced-indices",
];
const SIDE: usize = 129;
const GRID: usize = SIDE * SIDE * SIDE;
pub(crate) const SCALE: f32 = 131. / 128.;

pub(crate) struct ContourObservation {
    basis: [String; 8],
    replay: Option<String>,
    pub(crate) reference_glb_sha256: String,
    pub(crate) voxels: Vec<bool>,
    pub(crate) corners: usize,
    pub(crate) field: Vec<f32>,
    pub(crate) stages: [Geometry; 4],
    pub(crate) partition: Option<SolidObservation>,
}

pub(crate) struct Geometry {
    pub(crate) points: Vec<[f32; 3]>,
    pub(crate) faces: Vec<[u32; 3]>,
}

fn words(data: &[u8]) -> impl Iterator<Item = [u8; 4]> + '_ {
    data.as_chunks::<4>().0.iter().copied()
}

fn keys(data: &[u8]) -> impl Iterator<Item = usize> + '_ {
    words(data).map(|v| u32::from_le_bytes(v) as usize)
}

fn key_order(data: &[u8], cells: bool, cancel: &CancellationScope) -> Result<()> {
    let mut last = None;
    for (i, key) in keys(data).enumerate() {
        if i.is_multiple_of(8192) {
            cancel.bail_if_cancelled()?;
        }
        ensure!(
            key < GRID && last.is_none_or(|v| key > v),
            "Unordered contour key"
        );
        if cells {
            ensure!(
                [1, SIDE, SIDE * SIDE]
                    .into_iter()
                    .all(|d| (key / d) % SIDE < SIDE - 1),
                "Contour voxel extends beyond the grid"
            );
        }
        last = Some(key);
    }
    Ok(())
}

fn check_floats(data: &[u8], distance: bool, cancel: &CancellationScope) -> Result<()> {
    for (i, x) in words(data).map(f32::from_le_bytes).enumerate() {
        if i.is_multiple_of(8192) {
            cancel.bail_if_cancelled()?;
        }
        ensure!(
            x.abs() <= 4. && (!distance || x.abs() >= 1e-15),
            "Invalid contour coordinate or distance"
        );
    }
    Ok(())
}

fn triples(data: &[u8]) -> impl Iterator<Item = [[u8; 4]; 3]> + '_ {
    data.as_chunks::<4>().0.as_chunks::<3>().0.iter().copied()
}

/// Called in sequence after the fixed name, framing and digest checks.
/// Cross-references can only refer to earlier, accepted packets.
pub(super) fn check(
    set: &TraceSet,
    part: &TracePart,
    data: &[u8],
    i: usize,
    cancel: &CancellationScope,
) -> Result<()> {
    let rows = part.shape[0];
    let integer = matches!(i, 1 | 2 | 5 | 7 | 9 | 11);
    let columns = if i >= 4 { 3 } else { 1 };
    let limit = match i {
        0 => 4,
        1 => 128 * 128 * 128,
        2 | 3 => GRID,
        10 => 60_000,
        11 => 20_000,
        _ if integer => 1_000_000,
        _ => 500_000,
    };
    ensure!(
        (1..=limit).contains(&rows)
            && part.size == rows * columns * 4
            && part.dtype
                == if integer {
                    "torch.int32"
                } else {
                    "torch.float32"
                }
            && if columns == 3 {
                part.shape == [rows, 3]
            } else {
                part.shape == [rows]
            },
        "Unexpected layout of {}",
        part.name
    );
    match i {
        0 => ensure!(
            words(data)
                .map(f32::from_le_bytes)
                .map(f32::to_bits)
                .eq([SCALE.to_bits(), 0, 0, 0]),
            "Unexpected contour coordinate system"
        ),
        1 | 2 => key_order(data, i == 1, cancel)?,
        3 => {
            ensure!(rows == set.part(10).shape[0], "Missing corner distances");
            check_floats(data, true, cancel)?;
        }
        4 | 6 | 8 | 10 => check_floats(data, false, cancel)?,
        _ => {
            let count = set.part(8 + i - 1).shape[0];
            for (n, words) in triples(data).enumerate() {
                if n.is_multiple_of(4096) {
                    cancel.bail_if_cancelled()?;
                }
                let [a, b, c] = words.map(u32::from_le_bytes);
                ensure!(
                    (a.max(b).max(c) as usize) < count && a != b && b != c && a != c,
                    "Invalid triangle in {}",
                    part.name
                );
            }
            match i {
                7 => ensure!(
                    rows == set.part(13).shape[0],
                    "Sheet split changed face count"
                ),
                9 => ensure!(rows <= set.part(15).shape[0], "Trimming added faces"),
                11 => ensure!(rows == 20_000, "Unexpected reduction target"),
                _ => {}
            }
        }
    }
    Ok(())
}

pub(super) fn check_layout(set: &TraceSet, cancel: &CancellationScope) -> Result<()> {
    if set.partition {
        let _ = SolidObservation::read(set, cancel)?;
    }
    let mut seen = vec![false; GRID];
    for (i, key) in keys(set.bytes(10)).enumerate() {
        if i.is_multiple_of(8192) {
            cancel.bail_if_cancelled()?;
        }
        seen[key] = true;
    }
    let plane = SIDE * SIDE;
    for (i, key) in keys(set.bytes(9)).enumerate() {
        if i.is_multiple_of(4096) {
            cancel.bail_if_cancelled()?;
        }
        ensure!(
            [
                0,
                1,
                SIDE,
                SIDE + 1,
                plane,
                plane + 1,
                plane + SIDE,
                plane + SIDE + 1
            ]
            .into_iter()
            .all(|offset| seen[key + offset]),
            "Contour cell lacks a corner"
        );
    }
    Ok(())
}

fn geometry(data: &TraceSet, i: usize, cancel: &CancellationScope) -> Result<Geometry> {
    let mut points = Vec::with_capacity(data.part(i).shape[0]);
    for words in triples(data.bytes(i)) {
        if points.len().is_multiple_of(4096) {
            cancel.bail_if_cancelled()?;
        }
        points.push(words.map(f32::from_le_bytes));
    }
    let mut faces = Vec::with_capacity(data.part(i + 1).shape[0]);
    for words in triples(data.bytes(i + 1)) {
        if faces.len().is_multiple_of(4096) {
            cancel.bail_if_cancelled()?;
        }
        faces.push(words.map(u32::from_le_bytes));
    }
    Ok(Geometry { points, faces })
}

impl ContourObservation {
    pub(crate) fn common_replay(&self, peer: &Self) -> Result<String> {
        ensure!(
            self.basis == peer.basis && self.replay == peer.replay,
            "Contour peers must share the same neural tensors and decoder recording"
        );
        self.replay
            .clone()
            .ok_or_else(|| eyre!("Choose two export-only captures with --decoders"))
    }

    /// The optional raw input comes from the independently validated
    /// decoder recording of exactly the same eight terminal tensors.
    pub(crate) fn raw_surface(&self, root: &Path, cancel: &CancellationScope) -> Result<Geometry> {
        let (_, source) = capture(root, cancel)?;
        ensure!(
            source.mode == CaptureMode::Decoders
                && self
                    .basis
                    .iter()
                    .enumerate()
                    .all(|(i, digest)| &source.part(i).sha256 == digest),
            "Use matching --capture decoders results"
        );
        let mut points = Vec::new();
        for i in 13..17 {
            points.try_reserve(source.bytes(i).len() / 12)?;
            for words in triples(source.bytes(i)) {
                if points.len().is_multiple_of(16384) {
                    cancel.bail_if_cancelled()?;
                }
                points.push(words.map(f32::from_le_bytes));
            }
        }
        let mut faces = Vec::new();
        for i in 17..25 {
            faces.try_reserve(source.bytes(i).len() / 12)?;
            for words in triples(source.bytes(i)) {
                if faces.len().is_multiple_of(16384) {
                    cancel.bail_if_cancelled()?;
                }
                faces.push(words.map(u32::from_le_bytes));
            }
        }
        Ok(Geometry { points, faces })
    }

    pub(crate) fn read(reference: &Path, cancel: &CancellationScope) -> Result<Self> {
        let (reference_glb_sha256, set, replay) = capture_with_source(reference, cancel)?;
        ensure!(
            set.mode == CaptureMode::Contour,
            "Use a complete --capture contour recording"
        );
        let mut voxels = vec![false; GRID];
        for (i, key) in keys(set.bytes(9)).enumerate() {
            if i.is_multiple_of(8192) {
                cancel.bail_if_cancelled()?;
            }
            voxels[key] = true;
        }
        let mut field = vec![0.; GRID];
        for (i, (key, word)) in keys(set.bytes(10)).zip(words(set.bytes(11))).enumerate() {
            if i.is_multiple_of(8192) {
                cancel.bail_if_cancelled()?;
            }
            field[key] = f32::from_le_bytes(word);
        }
        Ok(Self {
            partition: set
                .partition
                .then(|| SolidObservation::read(&set, cancel))
                .transpose()?,
            basis: from_fn(|i| set.part(i).sha256.clone()),
            replay,
            reference_glb_sha256,
            voxels,
            corners: set.part(10).shape[0],
            field,
            stages: [
                geometry(&set, 12, cancel)?,
                geometry(&set, 14, cancel)?,
                geometry(&set, 16, cancel)?,
                geometry(&set, 18, cancel)?,
            ],
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use teamy_cancellation::CancellationToken;

    #[test]
    fn invalid_keys_or_zero_distances_do_not_reach_extraction() -> Result<()> {
        CancellationToken::new().with_scope(|scope| -> Result<()> {
            for invalid in [
                [1_u32, 1],
                [5, 2],
                [0, 128],
                [0, 129 * 129 * 128],
                [0, u32::MAX],
            ] {
                let data = invalid
                    .into_iter()
                    .flat_map(u32::to_le_bytes)
                    .collect::<Vec<_>>();
                let _ = key_order(&data, true, &scope).expect_err("invalid cube");
            }
            key_order(&128_u32.to_le_bytes(), false, &scope)?;
            for bad in [f32::NAN, 0., f32::INFINITY, 5.] {
                let _ =
                    check_floats(&bad.to_le_bytes(), true, &scope).expect_err("invalid distance");
            }
            Ok(())
        })
    }
}
