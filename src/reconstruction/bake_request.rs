use super::AssemblyInput;
use super::AssemblySession;
use super::BakeReport;
use super::bake_comparison::target_grid;
use super::bake_comparison::verify_target;
use super::glb;
use super::projection::Projection;
use super::source::Source;
use super::texel_grid::TexelGrid;
use crate::asset::Asset;
use crate::file_io;
use crate::sdk::Progress;
use eyre::Result;
use eyre::ensure;
use image::Rgb;
use image::RgbImage;
use std::array::from_fn;
use std::path::PathBuf;
use std::time::Duration;
use std::time::Instant;
use teamy_cancellation::CancellationScope;

/// Transfer a material onto the exact indexed geometry of a static GLB.
/// The two meshes must already use the same world coordinate system.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct BakeRequest {
    pub input: AssemblyInput,
    pub onto: PathBuf,
    pub output: PathBuf,
}

impl BakeRequest {
    fn target(&self, cancel: &CancellationScope) -> Result<(Asset, String, TexelGrid)> {
        ensure!(
            self.output
                .extension()
                .is_some_and(|s| s.eq_ignore_ascii_case("glb")),
            "Expected a .glb destination"
        );
        ensure!(!self.output.try_exists()?, "The destination already exists");
        let bytes = file_io::read(&self.onto, cancel)?;
        let hash = file_io::digest(&bytes, cancel)?;
        let target = Asset::decode(&bytes, cancel)?;
        let grid = target_grid(&target)?;
        Ok((target, hash, grid))
    }

    fn transfer(
        &self,
        grid: &mut TexelGrid,
        target: &Asset,
        report: &mut impl FnMut(&Progress),
        cancel: &CancellationScope,
    ) -> Result<usize> {
        let source = Source::read(&self.input, cancel)?;
        let count = source.mesh.faces.len();
        ensure!(count > 0, "Empty source surface");
        let phase = Instant::now();
        let mut last = phase;
        let mut index = Progress {
            phase: "Indexing source triangles".to_owned(),
            items_total: Some(count as u64),
            ..Progress::default()
        };
        report(&index);
        let mut session = AssemblySession::default();
        let projection = Projection::new(
            &source,
            None,
            &mut session,
            |done| {
                if done == count || last.elapsed() >= Duration::from_millis(350) {
                    index.items_done = done as u64;
                    index.eta_basis = AssemblySession::eta(done, count);
                    index.measure(phase.elapsed());
                    report(&index);
                    last = Instant::now();
                }
            },
            cancel,
        )?;
        let faces = target.faces.len();
        let started = Instant::now();
        let mut bake = Progress {
            phase: "Projecting target texels".to_owned(),
            items_total: Some(faces as u64),
            ..Progress::default()
        };
        grid.project(
            target,
            |point| projection.sample(point, cancel),
            |done| {
                if done == 0 || done == faces || last.elapsed() >= Duration::from_millis(350) {
                    bake.items_done = done as u64;
                    bake.measure(started.elapsed());
                    report(&bake);
                    last = Instant::now();
                }
            },
            cancel,
        )?;
        Ok(count)
    }

    /// Rust-only material transfer. The target maps are compared after
    /// projection. Their colors are never inputs to the projection or fill.
    ///
    /// # Errors
    /// Rejects invalid sources, unsuitable layouts, empty coverage,
    /// excessive work, cancelled operations and existing destinations.
    pub fn bake(
        &self,
        mut report: impl FnMut(&Progress),
        cancel: &CancellationScope,
    ) -> Result<BakeReport> {
        let begin = Instant::now();
        cancel.bail_if_cancelled()?;
        let mut progress = Progress {
            phase: "Validating bake inputs".into(),
            ..Progress::default()
        };
        report(&progress);
        let (target, target_sha256, mut grid) = self.target(cancel)?;
        let source_triangles = self.transfer(&mut grid, &target, &mut report, cancel)?;
        "Filling texture gaps".clone_into(&mut progress.phase);
        report(&progress);
        grid.fill(cancel)?;
        let maps = grid.maps(cancel)?;
        "Encoding GLB".clone_into(&mut progress.phase);
        report(&progress);
        let bytes = glb::encode_target(&target, maps.each_ref(), cancel)?;
        drop(maps);
        progress.bytes_total = Some(bytes.len() as u64);
        "Checking geometry".clone_into(&mut progress.phase);
        report(&progress);
        let output = Asset::decode(&bytes, cancel)?;
        verify_target(&target, &output, cancel)?;
        let (covered, filled) = grid.measure(&target, &output, cancel)?;
        drop(grid);
        let inspection = output.inspect(cancel)?;
        let sha256 = file_io::digest(&bytes, cancel)?;
        "Writing GLB".clone_into(&mut progress.phase);
        report(&progress);
        let output = file_io::write_new(&self.output, &bytes, cancel)?;
        progress.items_total = Some(inspection.triangles as u64);
        progress.items_done = inspection.triangles as u64;
        progress.bytes_done = bytes.len() as u64;
        "Complete".clone_into(&mut progress.phase);
        progress.measure(begin.elapsed());
        report(&progress);
        Ok(BakeReport {
            volume_sampling: matches!(self.input, AssemblyInput::Volume { .. }),
            target_sha256,
            source_triangles,
            covered,
            filled,
            output,
            sha256,
            inspection,
            progress,
        })
    }
}

impl TexelGrid {
    #[expect(
        clippy::cast_possible_truncation,
        clippy::cast_sign_loss,
        reason = "Finite material values are clamped to bytes. Pixel coordinates lie within 4096 square."
    )]
    pub(super) fn maps(&self, cancel: &CancellationScope) -> Result<[RgbImage; 2]> {
        let width = u32::try_from(self.width)?;
        let height = u32::try_from(self.height)?;
        let mut base = RgbImage::new(width, height);
        let mut surface = RgbImage::new(width, height);
        for (index, row) in self.texels.chunks_exact(self.width).enumerate() {
            cancel.bail_if_cancelled()?;
            let y = index as u32;
            for (at, texel) in row.iter().enumerate() {
                let x = at as u32;
                // Hybrid converts positive floats to uint8 by truncation.
                let [red, green, blue, metal, rough] =
                    from_fn(|i| (255. * texel[i].clamp(0., 1.)) as u8);
                base.put_pixel(x, y, Rgb([red, green, blue]));
                surface.put_pixel(x, y, Rgb([255, rough, metal]));
            }
        }
        Ok([base, surface])
    }
}
