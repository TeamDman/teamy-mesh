use super::packet_header::PacketHeader;
use crate::file_io;
use crate::model::DecodeReport;
use eyre::Result;
use eyre::ensure;
use eyre::eyre;
use teamy_cancellation::CancellationScope;

pub(super) struct Packet<'a> {
    pub version: Option<String>,
    pub positions: &'a [u8],
    pub faces: &'a [u8],
    pub levels: [&'a [u8]; 4],
    pub materials: &'a [u8],
}

impl<'a> Packet<'a> {
    pub fn read(
        bytes: &'a [u8],
        shape: &DecodeReport,
        paint: &DecodeReport,
        cancel: &CancellationScope,
    ) -> Result<Self> {
        ensure!(bytes.len() >= 4, "Missing packet length");
        let size = usize::try_from(u32::from_le_bytes(bytes[..4].try_into()?))?;
        ensure!(
            (2..=65536).contains(&size) && size <= bytes.len() - 4,
            "Invalid packet length"
        );
        let (header, mut rest) = bytes[4..].split_at(size);
        let meta: PacketHeader = facet_json::from_slice(header)?;
        ensure!(
            meta.device == "cpu" && !meta.version.trim().is_empty(),
            "Expected a versioned CPU decoder packet"
        );
        if matches!(meta.group.as_str(), "" | "fixture") {
            // The combined fixture has an extra cascade output before the
            // detail decoder arrays. Check its integrity before advancing.
            let grid = meta
                .files
                .get("occupancy-64.u8")
                .ok_or_else(|| eyre!("Missing fixture grid"))?;
            ensure!(
                meta.files.len() == 8
                    && grid.shape == [64, 64, 64]
                    && grid.size == 262_144
                    && grid.size <= rest.len()
                    && file_io::digest(&rest[..grid.size], cancel)? == grid.sha256,
                "Invalid fixture grid"
            );
            rest = &rest[grid.size..];
        } else {
            ensure!(
                meta.group == "detail" && meta.files.len() == 7,
                "Expected a detail or fixture packet"
            );
        }
        let positions = meta.load(
            &mut rest,
            "vertices.f32",
            3,
            DecodeReport::MAX_OUTPUT_CELLS,
            cancel,
        )?;
        let faces = meta.load(
            &mut rest,
            "triangles.u32",
            3,
            DecodeReport::MAX_RAW_TRIANGLES,
            cancel,
        )?;
        let mut levels: [&[u8]; 4] = [&[]; 4];
        for (i, limit) in [32_768, 131_072, 524_288, 1_572_864]
            .into_iter()
            .enumerate()
        {
            levels[i] = meta.load(&mut rest, &format!("flags-{i}.u8"), 1, limit, cancel)?;
        }
        meta.check(shape, paint, levels[0].len())?;
        let materials = meta.load(
            &mut rest,
            "materials.f32",
            6,
            DecodeReport::MAX_OUTPUT_CELLS,
            cancel,
        )?;
        ensure!(
            rest.is_empty() && materials.len() == positions.len() * 2,
            "Invalid material rows or trailing data"
        );
        Ok(Self {
            version: Some(meta.version),
            positions,
            faces,
            levels,
            materials,
        })
    }
}
