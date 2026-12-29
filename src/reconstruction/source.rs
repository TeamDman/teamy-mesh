use super::AssemblyInput;
use super::geometry_key::GeometryKey;
use super::material::Material;
use super::sparse_volume::SparseVolume;
use super::surface::Surface;
use crate::asset::Asset;
use crate::file_io;
use crate::model::DecodeReport;
use crate::model::DecodeTarget;
use eyre::Result;
use eyre::ensure;
use eyre::eyre;
use std::path::Path;
use teamy_cancellation::CancellationScope;

pub(super) struct Source {
    pub(super) key: GeometryKey,
    pub(super) mesh: Surface,
    pub(super) material: Material,
}

fn array<const N: usize, T: Copy + Default>(
    dir: &Path,
    report: &DecodeReport,
    name: &str,
    count: usize,
    parse: fn([u8; 4]) -> T,
    cancel: &CancellationScope,
) -> Result<Vec<[T; N]>> {
    let size = count * N * 4;
    let bytes = report.checked_file(dir, name, size, cancel)?;
    let mut result = Vec::new();
    result.try_reserve_exact(count)?;
    for (i, chunk) in bytes.chunks_exact(N * 4).enumerate() {
        if i.is_multiple_of(8192) {
            cancel.bail_if_cancelled()?;
        }
        let mut row = [T::default(); N];
        for (entry, word) in row.iter_mut().zip(chunk.as_chunks::<4>().0) {
            *entry = parse(*word);
        }
        result.push(row);
    }
    Ok(result)
}

impl Source {
    pub(super) fn read(input: &AssemblyInput, cancel: &CancellationScope) -> Result<Self> {
        match input {
            AssemblyInput::Glb(path) => {
                let bytes = file_io::read(path, cancel)?;
                let key = GeometryKey::Glb(file_io::digest(&bytes, cancel)?);
                Self::from_asset(Asset::decode(&bytes, cancel)?, key, cancel)
            }
            AssemblyInput::Decoded {
                surface,
                appearance,
            } => Self::from_decoders(surface, appearance, None, cancel),
            AssemblyInput::Volume {
                surface,
                appearance,
                occupancy,
            } => Self::from_decoders(surface, appearance, Some(occupancy), cancel),
        }
    }

    fn from_decoders(
        surface: &Path,
        appearance: &Path,
        occupancy: Option<&Path>,
        cancel: &CancellationScope,
    ) -> Result<Self> {
        let geometry = DecodeReport::receipt(surface, DecodeTarget::Surface, cancel)?;
        let texture = DecodeReport::receipt(appearance, DecodeTarget::Texture, cancel)?;
        let count = geometry.output_cells;
        let guide =
            file_io::read_limited(&surface.join("subdivisions.bin"), 8 * 1024 * 1024, cancel)?;
        ensure!(
            geometry.guide_sha256.as_ref() == Some(&file_io::digest(&guide, cancel)?),
            "Surface subdivision guide changed after decoding"
        );
        let grid = if let Some(path) = occupancy {
            let mask = file_io::read_limited(path, 64 * 64 * 64, cancel)?;
            ensure!(
                mask.len() == 64 * 64 * 64
                    && file_io::digest(&mask, cancel)? == geometry.occupancy_sha256,
                "Texture grid differs from the decoder input"
            );
            let roots = *geometry
                .grid_counts
                .first()
                .ok_or_else(|| eyre!("Missing root count"))?;
            let levels = DecodeReport::subdivisions(&guide, &geometry.occupancy_sha256, roots)?;
            ensure!(
                geometry.grid_counts == texture.grid_counts
                    && geometry
                        .grid_counts
                        .iter()
                        .copied()
                        .eq(levels.iter().map(Vec::len).chain([count])),
                "Material and subdivision counts differ"
            );
            Some((mask, levels))
        } else {
            None
        };
        drop(guide);
        ensure!(
            texture.output_cells == count
                && texture.occupancy_sha256 == geometry.occupancy_sha256
                && texture.guide_sha256 == geometry.guide_sha256
                && geometry.files.get("subdivisions.bin") == geometry.guide_sha256.as_ref(),
            "Geometry and material subdivision guides do not match"
        );
        let triangles = geometry
            .triangles
            .ok_or_else(|| eyre!("Missing source triangle count"))?;
        ensure!(
            (1..=DecodeReport::MAX_RAW_TRIANGLES).contains(&triangles),
            "Expected between 1 and 8000000 source triangles"
        );
        let points = array(
            surface,
            &geometry,
            "vertices.f32",
            count,
            f32::from_le_bytes,
            cancel,
        )?;
        let faces = array(
            surface,
            &geometry,
            "triangles.u32",
            triangles,
            u32::from_le_bytes,
            cancel,
        )?;
        let mut values = array::<6, _>(
            appearance,
            &texture,
            "materials.f32",
            count,
            f32::from_le_bytes,
            cancel,
        )?;
        for (i, row) in values.iter_mut().enumerate() {
            if i.is_multiple_of(8192) {
                cancel.bail_if_cancelled()?;
            }
            for v in row {
                ensure!(v.is_finite(), "Non-finite material");
                *v = v.clamp(0., 1.);
            }
        }
        Ok(Self {
            key: GeometryKey::decoded(&geometry)?,
            mesh: Surface { points, faces },
            material: if let Some((mask, levels)) = grid {
                Material::Volume(SparseVolume::new(&mask, levels, values, cancel)?)
            } else {
                Material::Samples(values)
            },
        })
    }

    fn from_asset(asset: Asset, key: GeometryKey, cancel: &CancellationScope) -> Result<Self> {
        ensure!(
            asset.faces.len() <= 8_000_000 && asset.positions.len() <= 8_000_000,
            "Source exceeds reconstruction limits"
        );
        let mut faces = Vec::with_capacity(asset.faces.len());
        for (i, [a, b, c]) in asset.faces.into_iter().enumerate() {
            if i.is_multiple_of(8192) {
                cancel.bail_if_cancelled()?;
            }
            faces.push([u32::try_from(a)?, u32::try_from(b)?, u32::try_from(c)?]);
        }
        Ok(Self {
            key,
            mesh: Surface {
                points: asset.positions,
                faces,
            },
            material: Material::Map {
                uv: asset.uv,
                base: asset.base,
                packed: asset.surface,
                factors: asset.factors,
            },
        })
    }
}
