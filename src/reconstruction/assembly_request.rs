use super::AssemblyInput;
use super::AssemblyReport;
use super::atlas::Atlas;
use super::field::Field;
use super::frame::Frame;
use super::glb;
use super::projection::Projection;
use super::source::Source;
use crate::asset::Asset;
use crate::file_io;
use crate::sdk::Progress;
use crate::sdk::Settings;
use eyre::Result;
use eyre::ensure;
use std::path::PathBuf;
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

    /// Progress counts baked triangles and final GLB bytes independently.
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
        let mut publish = |progress: &mut Progress, phase: &str| {
            phase.clone_into(&mut progress.phase);
            progress.measure(started.elapsed());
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
        let (mut mesh, step, extracted_triangles) = if self.preserve {
            ensure!(
                source_triangles <= 400_000,
                "At most 400000 source triangles can be preserved"
            );
            (source.mesh.referenced(cancel)?, None, source_triangles)
        } else {
            publish(&mut progress, "Filling volume");
            let field = Field::from_surface(&source.mesh, self.remesh, cancel)?;
            publish(&mut progress, "Extracting surface");
            let mut extracted = field.extract(cancel)?;
            let step = field.step;
            drop(field);
            let count = extracted.faces.len();
            extracted.reduce(
                usize::try_from(self.triangles)?,
                |left| {
                    publish(
                        &mut progress,
                        &format!("Reducing surface · {left} triangles remain"),
                    );
                },
                cancel,
            )?;
            ensure!(
                extracted.faces.len() <= 400_000,
                "No safe reduction below 400000 triangles. Choose a coarser grid"
            );
            (extracted, Some(step), count)
        };
        progress.items_total = Some(u64::try_from(mesh.faces.len())?);
        publish(&mut progress, "Indexing source triangles");
        let projection = Projection::new(&source, frame.as_ref(), cancel)?;
        if let Some(step) = step {
            publish(&mut progress, "Projecting reduced geometry");
            mesh.refine(&projection, step, cancel)?;
        }
        publish(&mut progress, "Packing texture charts");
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
        publish(&mut progress, "Complete");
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
