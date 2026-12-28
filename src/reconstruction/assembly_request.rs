use super::AssemblyInput;
use super::AssemblyReport;
use super::atlas::Atlas;
use super::field::Field;
use super::frame::Frame;
use super::glb;
use super::projection::Projection;
use super::source::Source;
use super::surface::Surface;
use crate::asset::Asset;
use crate::file_io;
use crate::sdk::EtaBasis;
use crate::sdk::Progress;
use crate::sdk::Settings;
use eyre::Result;
use eyre::ensure;
use std::path::PathBuf;
use std::time::Duration;
use std::time::Instant;
use teamy_cancellation::CancellationScope;

/// Native, deterministic CPU remeshing, simplification, material projection and GLB writing.
/// No reference runtime or weights are needed to process decoder receipts or an existing GLB.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct AssemblyRequest {
    pub input: AssemblyInput,
    /// Preserve the original faces and report their topology, including any open edges.
    pub preserve: bool,
    pub output: PathBuf,
    pub triangles: u32,
    pub texture: u32,
    pub remesh: u32,
}
impl AssemblyRequest {
    /// # Errors
    /// Rejects settings outside the voxel, face or UV atlas budgets.
    pub fn validate(&self) -> Result<()> {
        Self::check_budget(self.triangles, self.texture, self.remesh)?;
        ensure!(
            self.output
                .extension()
                .is_some_and(|e| e.eq_ignore_ascii_case("glb")),
            "Expected a .glb destination"
        );
        ensure!(!self.output.try_exists()?, "The destination already exists");
        Ok(())
    }

    pub(crate) fn check_budget(triangles: u32, texture: u32, remesh: u32) -> Result<()> {
        Settings {
            triangles,
            texture,
            remesh,
            ..Settings::default()
        }
        .validate()?;
        let max = (texture / 2).pow(2).min(400_000);
        ensure!(
            (4..=max).contains(&triangles),
            "The native exporter supports 4 to {max} triangles at {texture}px"
        );
        Ok(())
    }

    fn surface(
        &self,
        source: &Surface,
        mut report: impl FnMut(&mut Progress, &str),
        cancel: &CancellationScope,
    ) -> Result<(Surface, Option<f32>, usize)> {
        let mut stage = Progress {
            eta_basis: EtaBasis::Unavailable,
            ..Progress::default()
        };
        if self.preserve {
            let count = source.faces.len();
            ensure!(
                count <= 400_000,
                "At most 400000 source triangles can be preserved"
            );
            return Ok((source.referenced(cancel)?, None, count));
        }
        report(&mut stage, "Filling volume");
        let field = Field::from_surface(source, self.remesh, cancel)?;
        report(&mut stage, "Extracting surface");
        let mut extracted = field.extract(cancel)?;
        let step = field.step;
        drop(field);
        let count = extracted.faces.len();
        let target = usize::try_from(self.triangles)?;
        // A valid interior-edge collapse always removes two triangles.
        let planned = count.saturating_sub(target).next_multiple_of(2);
        stage.items_total = Some(u64::try_from(planned)?);
        extracted.reduce(
            target,
            |left| {
                stage.items_done = count.saturating_sub(left) as u64;
                report(&mut stage, "Reducing surface · triangles removed");
            },
            cancel,
        )?;
        ensure!(
            extracted.faces.len() <= 400_000,
            "No safe reduction below 400000 triangles. Choose a coarser grid"
        );
        Ok((extracted, Some(step), count))
    }

    /// Reports indexed source faces, baked output triangles and final GLB
    /// bytes in separate phases. The receipt counts output faces and bytes.
    /// # Errors
    /// Propagates source validation, rendering, inspection, no-overwrite and cancellation errors.
    pub fn assemble(
        &self,
        mut observe: impl FnMut(&Progress),
        cancel: &CancellationScope,
    ) -> Result<AssemblyReport> {
        let started = Instant::now();
        cancel.bail_if_cancelled()?;
        self.validate()?;
        let mut progress = Progress::default();
        let mut current = started;
        let mut publish = |progress: &mut Progress, phase: &str| {
            if progress.phase != phase {
                current = Instant::now();
                phase.clone_into(&mut progress.phase);
            }
            progress.measure(current.elapsed());
            observe(progress);
        };
        publish(&mut progress, "Validating source");
        let mut source = Source::read(&self.input, cancel)?;
        let frame = if self.preserve {
            None
        } else {
            Some(Frame::center(&mut source.mesh, self.remesh, cancel)?)
        };
        let source_triangles = source.mesh.faces.len();
        let (mut mesh, step, extracted_triangles) =
            self.surface(&source.mesh, &mut publish, cancel)?;
        let mut index = Progress {
            items_total: Some(u64::try_from(source_triangles)?),
            ..Progress::default()
        };
        publish(&mut index, "Indexing source triangles");
        let mut last = Instant::now();
        let projection = Projection::new(
            &source,
            frame.as_ref(),
            |done| {
                if done == source_triangles || last.elapsed() >= Duration::from_millis(400) {
                    index.items_done = done as u64;
                    publish(&mut index, "Indexing source triangles");
                    last = Instant::now();
                }
            },
            cancel,
        )?;
        if let Some(step) = step {
            publish(&mut progress, "Projecting reduced geometry");
            mesh.refine(&projection, step, cancel)?;
        }
        publish(&mut progress, "Packing texture charts");
        progress.items_total = Some(u64::try_from(mesh.faces.len())?);
        let atlas = Atlas::bake(
            &mesh,
            &projection,
            self.texture,
            |done| {
                progress.items_done = done as u64;
                publish(&mut progress, "Baking materials");
            },
            cancel,
        )?;
        let charts = atlas.charts;
        drop(projection);
        drop(source);
        if let Some(frame) = frame {
            frame.restore(&mut mesh, cancel)?;
        }
        publish(&mut progress, "Encoding GLB");
        let data = glb::encode(&mesh, &atlas, cancel)?;
        drop(atlas);
        drop(mesh);
        progress.bytes_total = Some(u64::try_from(data.len())?);
        publish(&mut progress, "Inspecting GLB");
        let inspection = Asset::decode(&data, cancel)?.inspect(cancel)?;
        let sha256 = file_io::digest(&data, cancel)?;
        publish(&mut progress, "Writing GLB");
        let output = file_io::write_new(&self.output, &data, cancel)?;
        progress.bytes_done = u64::try_from(data.len())?;
        "Complete".clone_into(&mut progress.phase);
        progress.measure(started.elapsed());
        observe(&progress);
        Ok(AssemblyReport {
            volume_sampling: matches!(self.input, AssemblyInput::Volume { .. }),
            source_triangles,
            extracted_triangles,
            requested_triangles: (!self.preserve).then_some(self.triangles),
            charts,
            remesh: (!self.preserve).then_some(self.remesh),
            output,
            sha256,
            inspection,
            progress,
        })
    }
}
