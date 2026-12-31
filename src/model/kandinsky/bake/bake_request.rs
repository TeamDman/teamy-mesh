use super::BakeComparison;
use super::BakeReport;
use super::Layout;
use super::Pixel;
use super::SIZE;
use super::geometry::Geometry;
use super::merge::Merge;
use super::passes::Passes;
use super::raster::Raster;
use crate::asset::Asset;
use crate::file_io;
use crate::reconstruction::encode_target;
use crate::reconstruction::gltf_uv;
use crate::sdk::Progress;
use eyre::Result;
use eyre::ensure;
use image::RgbImage;
use std::fs;
use std::path::Path;
use std::time::Instant;
use teamy_cancellation::CancellationScope;

#[derive(Debug)]
pub struct BakeRequest<'a> {
    pub layout: &'a Path,
    pub views: &'a Path,
    pub maps: &'a Path,
    pub output: &'a Path,
    pub compare: Option<&'a Path>,
}

fn encode(
    mesh: Layout,
    geometry: &Geometry,
    pixels: &[Pixel],
    cancel: &CancellationScope,
) -> Result<Vec<u8>> {
    ensure!(pixels.len() == SIZE * SIZE, "Invalid atlas size");
    let mut base = Vec::with_capacity(3 * pixels.len());
    let mut surface = Vec::with_capacity(3 * pixels.len());
    for chunk in pixels.chunks(4096) {
        cancel.bail_if_cancelled()?;
        for &[r, g, b, rough, metal] in chunk {
            base.extend([r, g, b]);
            surface.extend([0, rough, metal]);
        }
    }
    let rgb = |data| {
        RgbImage::from_raw(2048, 2048, data).ok_or_else(|| eyre::eyre!("Missing atlas pixels"))
    };
    let mut uv = Vec::with_capacity(mesh.uv.len());
    for chunk in mesh.uv.chunks(4096) {
        cancel.bail_if_cancelled()?;
        uv.extend(chunk.iter().copied().map(gltf_uv));
    }
    let mut faces = Vec::with_capacity(mesh.faces.len());
    for chunk in mesh.faces.chunks(4096) {
        cancel.bail_if_cancelled()?;
        faces.extend(chunk.iter().map(|f| f.map(|v| v as usize)));
    }
    let asset = Asset {
        has_material: true,
        positions: mesh.points,
        normals: geometry.export_normals(),
        uv,
        faces,
        base: rgb(base)?,
        surface: rgb(surface)?,
        factors: [1., 1.],
        double_sided: false,
        generator: None,
        bytes: 0,
    };
    encode_target(&asset, asset.maps(), cancel)
}

impl BakeRequest<'_> {
    /// Reproject, resolve camera conflicts, fill missing texels and encode
    /// the original indexed surface with two embedded PNGs.
    ///
    /// # Errors
    /// Returns invalid tensor, output, unsupported mesh, or cancellation errors.
    pub fn bake(
        &self,
        mut notify: impl FnMut(&Progress),
        cancel: &CancellationScope,
    ) -> Result<BakeReport> {
        let started = Instant::now();
        cancel.bail_if_cancelled()?;
        fs::create_dir(self.output)?;
        notify(&Progress {
            phase: "Kandinsky3D UV rasterization".into(),
            ..Progress::default()
        });
        let mesh = Layout::read(self.layout, cancel)?;
        let geometry = Geometry::new(&mesh, cancel)?;
        let field = Raster::project(&mesh, &geometry, cancel)?;
        let passes = Passes::read(self.views, self.maps, cancel)?;
        let merge = Merge::combine(&field, &passes, &mut notify, cancel)?;
        drop(passes);
        notify(&Progress {
            phase: "Kandinsky3D UV patch and seam fill".into(),
            ..Progress::default()
        });
        let (pixels, fill) = merge.fill(&mesh, &field, cancel)?;
        let comparison = self
            .compare
            .map(|dir| BakeComparison::compare(dir, &field, &merge, &pixels, cancel))
            .transpose()?;
        let covered_texels = field.covered;
        let degenerate_uv = field.degenerate;
        drop(field);
        notify(&Progress {
            phase: "Kandinsky3D embedded PBR export".into(),
            ..Progress::default()
        });
        let vertices = mesh.points.len();
        let triangles = mesh.faces.len();
        let glb = encode(mesh, &geometry, &pixels, cancel)?;
        let sha256 = file_io::digest(&glb, cancel)?;
        file_io::write_new(&self.output.join("model.glb"), &glb, cancel)?;
        let result = BakeReport {
            vertices,
            triangles,
            degenerate_uv,
            covered_texels,
            observed_texels: merge.observed.iter().filter(|&&v| v).count(),
            conflicts: merge.conflicts,
            owner_regions: merge.owners,
            cameras: merge.cameras,
            fill,
            comparison,
            bytes: glb.len(),
            sha256,
            elapsed_ms: u64::try_from(started.elapsed().as_millis())?,
        };
        file_io::write_new(
            &self.output.join("bake.json"),
            facet_json::to_string(&result)?.as_bytes(),
            cancel,
        )?;
        Ok(result)
    }
}
