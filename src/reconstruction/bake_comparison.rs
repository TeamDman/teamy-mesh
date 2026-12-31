use super::MapError;
use super::texel_grid::TexelGrid;
use crate::asset::Asset;
use crate::file_io;
use eyre::Result;
use eyre::ensure;
use facet::Facet;
use std::path::Path;
use teamy_cancellation::CancellationScope;

/// Five raw channel differences on identical geometry and map dimensions.
/// Scalar factors are reported separately in roughness, metallic order.
#[derive(Clone, Debug, PartialEq, Facet)]
pub struct BakeComparison {
    pub reference_sha256: String,
    pub native_sha256: String,
    pub reference_factors: [f64; 2],
    pub native_factors: [f64; 2],
    pub covered: MapError,
    pub filled: MapError,
}

fn load(path: &Path, cancel: &CancellationScope) -> Result<(Asset, String)> {
    let bytes = file_io::read(path, cancel)?;
    let digest = file_io::digest(&bytes, cancel)?;
    Ok((Asset::decode(&bytes, cancel)?, digest))
}

pub(super) fn verify_target(
    before: &Asset,
    after: &Asset,
    cancel: &CancellationScope,
) -> Result<()> {
    ensure!(
        before.double_sided == after.double_sided
            && before.faces.len() == after.faces.len()
            && before.positions.len() == after.positions.len(),
        "Changed target topology"
    );
    for (a, b) in before.faces.chunks(4096).zip(after.faces.chunks(4096)) {
        cancel.bail_if_cancelled()?;
        ensure!(a == b, "Changed target indices");
    }
    for start in (0..before.positions.len()).step_by(4096) {
        cancel.bail_if_cancelled()?;
        let range = start..(start + 4096).min(before.positions.len());
        ensure!(
            range
                .into_iter()
                .all(|i| before.positions[i].map(f32::to_bits)
                    == after.positions[i].map(f32::to_bits)
                    && before.normals[i].map(f32::to_bits) == after.normals[i].map(f32::to_bits)
                    && before.uv[i].map(f32::to_bits) == after.uv[i].map(f32::to_bits)),
            "Changed target attributes"
        );
    }
    Ok(())
}

pub(super) fn target_grid(asset: &Asset) -> Result<TexelGrid> {
    ensure!(
        asset.has_material(),
        "A bake target requires an embedded atlas"
    );
    ensure!(
        (1..=400_000).contains(&asset.faces.len())
            && (1..=1_200_000).contains(&asset.positions.len()),
        "Expected at most 400000 target triangles and 1200000 target vertices"
    );
    let (width, height) = asset.base.dimensions();
    ensure!(
        asset.surface.dimensions() == (width, height),
        "Expected equal base and metallic-roughness map sizes"
    );
    TexelGrid::new(width as usize, height as usize)
}

impl BakeComparison {
    /// Reread two local files and rasterize UV coverage independently of
    /// the original bake. No material source or model is needed.
    /// # Errors
    /// Rejects layout changes, invalid UVs, excessive work and cancellation.
    pub fn compare(reference: &Path, native: &Path, cancel: &CancellationScope) -> Result<Self> {
        let (target, reference_sha256) = load(reference, cancel)?;
        let mut mask = target_grid(&target)?;
        let (candidate, native_sha256) = load(native, cancel)?;
        verify_target(&target, &candidate, cancel)?;
        mask.project(&target, |_| Ok([0.; 5]), |_| {}, cancel)?;
        let (covered, filled) = mask.measure(&target, &candidate, cancel)?;
        Ok(Self {
            reference_sha256,
            native_sha256,
            reference_factors: target.factors,
            native_factors: candidate.factors,
            covered,
            filled,
        })
    }
}

impl TexelGrid {
    pub(super) fn measure(
        &self,
        target: &Asset,
        output: &Asset,
        cancel: &CancellationScope,
    ) -> Result<(MapError, MapError)> {
        let dimensions = target.base.dimensions();
        ensure!(
            output.base.dimensions() == dimensions && output.surface.dimensions() == dimensions,
            "Changed material map dimensions"
        );
        let mut covered = MapError::default();
        let mut filled = MapError::default();
        let channels = |asset: &Asset, x, y| {
            let [r, g, b] = asset.base.get_pixel(x, y).0;
            let [_, rough, metal] = asset.surface.get_pixel(x, y).0;
            [r, g, b, metal, rough]
        };
        for (index, row) in self.texels.chunks_exact(self.width).enumerate() {
            cancel.bail_if_cancelled()?;
            let y = u32::try_from(index)?;
            for (at, texel) in row.iter().enumerate() {
                let x = u32::try_from(at)?;
                let delta = if texel[5] > 0. {
                    &mut covered
                } else {
                    &mut filled
                };
                delta.compare(channels(target, x, y), channels(output, x, y));
            }
        }
        covered.finish();
        filled.finish();
        Ok((covered, filled))
    }
}
