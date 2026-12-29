use super::AssemblyInput;
use super::AssemblyReport;
use super::AssemblySession;
use super::PostprocessReport;
use super::atlas::Atlas;
use super::closing::Closing;
use super::export_timing::ExportClock;
use super::field::Field;
use super::frame::Frame;
use super::glb;
use super::projection::Projection;
use super::reduced_surface::Recipe;
use super::reduced_surface::ReducedSurface;
use super::reduced_surface::WorkingSurface;
use super::source::Source;
use super::surface::Surface;
use crate::asset::Asset;
use crate::asset::Inspection;
use crate::asset::sub;
use crate::file_io;
use crate::sdk::Contour;
use crate::sdk::EtaBasis;
use crate::sdk::MaterialSampling;
use crate::sdk::Postprocess;
use crate::sdk::Progress;
use crate::sdk::Reduction;
use crate::sdk::Settings;
use crate::sdk::UvMode;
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
    pub postprocess: Postprocess,
    pub contour: Contour,
    pub reduction: Reduction,
    pub uv_mode: UvMode,
}
impl AssemblyRequest {
    /// # Errors
    /// Rejects settings outside the voxel, face or UV atlas budgets.
    pub fn validate(&self) -> Result<()> {
        Self::check_budget(self.triangles, self.texture, self.remesh)?;
        ensure!(
            !self.preserve || self.reduction == Reduction::Quadric,
            "Omit custom reduction when preserving original faces"
        );
        ensure!(
            !self.preserve || self.contour == Contour::Tetrahedra,
            "Omit dual contouring when preserving original faces"
        );
        ensure!(
            !self.preserve || self.postprocess == Postprocess::None,
            "Select no postprocessing when preserving original faces"
        );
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

    fn coordinate_frame(
        &self,
        mesh: &mut Surface,
        cancel: &CancellationScope,
    ) -> Result<Option<Frame>> {
        if self.preserve {
            ensure!(
                mesh.faces.len() <= 400_000,
                "At most 400000 source triangles can be preserved"
            );
            return Ok(None);
        }
        if matches!(
            self.contour,
            Contour::Closing | Contour::Solid | Contour::Band
        ) && !matches!(self.input, AssemblyInput::Glb(_))
        {
            let [low, high] = mesh.bounds(cancel)?;
            let span = sub(high, low).into_iter().fold(0_f32, f32::max);
            // Retain the native decoder's original coordinates on the
            // fixed TRELLIS grid. Imported GLBs are always normalized.
            if span >= 0.5 && low.into_iter().chain(high).all(|v| v.abs() <= 0.51) {
                return Ok(None);
            }
        }
        Ok(Some(Frame::center(mesh, self.remesh, cancel)?))
    }

    fn surface(
        &self,
        source: &Surface,
        index: &mut AssemblySession,
        mut report: impl FnMut(&mut Progress, &str),
        cancel: &CancellationScope,
    ) -> Result<(Surface, Option<f32>, PostprocessReport)> {
        let mut stage = Progress {
            eta_basis: EtaBasis::Unavailable,
            ..Progress::default()
        };
        if self.preserve {
            let count = source.faces.len();
            return Ok((
                source.referenced(cancel)?,
                None,
                PostprocessReport {
                    input_triangles: count,
                    ..PostprocessReport::default()
                },
            ));
        }
        let mut solid = None;
        let (mut extracted, step) = match self.contour {
            Contour::Solid | Contour::Band => {
                let (field, counts) = if self.contour == Contour::Band {
                    report(&mut stage, "Preparing narrow-band distances");
                    index.with_band(
                        source,
                        Closing::pitch_for(self.remesh)?,
                        cancel,
                        |mesh, nearest| {
                            Closing::solid(mesh, nearest, self.remesh, &mut report, cancel)
                        },
                    )?
                } else {
                    Closing::solid(source, index, self.remesh, &mut report, cancel)?
                };
                solid = Some(counts);
                report(&mut stage, "Extracting the solid surface");
                (field.surface(cancel)?, None)
            }
            Contour::Closing => {
                let field = Closing::from_surface(source, index, self.remesh, &mut report, cancel)?;
                report(&mut stage, "Extracting closed surface");
                // The retracted surface retains the half-cell offset.
                // Projecting vertices again would undo the closing.
                (field.surface(cancel)?, None)
            }
            recipe => {
                report(&mut stage, "Filling volume");
                let field = Field::from_surface(source, self.remesh, cancel)?;
                report(&mut stage, "Extracting surface");
                let mesh = if recipe == Contour::Dual {
                    field.dual(cancel)?
                } else {
                    field.extract(cancel)?
                };
                (mesh, Some(field.step))
            }
        };
        let mut details = extracted.postprocess(self.postprocess, &mut report, cancel)?;
        details.contour = Some(self.contour);
        details.solid = solid;
        let count = extracted.faces.len();
        let target = usize::try_from(self.triangles)?;
        // A valid interior-edge collapse always removes two triangles.
        let planned = count.saturating_sub(target).next_multiple_of(2);
        stage.items_total = Some(u64::try_from(planned)?);
        details.reduction = Some(self.reduction);
        let progress = |left| {
            stage.items_done = count.saturating_sub(left) as u64;
            if stage
                .items_total
                .is_some_and(|total| stage.items_done > total)
            {
                // Midpoint preparation can also remove invalid faces.
                stage.items_total = None;
            }
            report(&mut stage, "Reducing surface · triangles removed");
        };
        match self.reduction {
            Reduction::Quadric | Reduction::Checked => {
                let checked = self.reduction == Reduction::Checked;
                let rejected = extracted.reduce(target, checked, progress, cancel)?;
                if checked {
                    details.rejected_contacts = Some(rejected);
                }
            }
            Reduction::Midpoint => {
                let rounds = extracted.midpoint(target, progress, cancel)?;
                details.midpoint_rounds = Some(rounds.len());
            }
        }
        ensure!(
            extracted.faces.len() <= 400_000,
            "No safe reduction below 400000 triangles. Choose a coarser grid"
        );
        Ok((extracted, step, details))
    }

    /// Reports indexed source faces, baked output triangles and final GLB
    /// bytes in separate phases. The receipt counts output faces and bytes.
    /// # Errors
    /// Propagates source validation, rendering, inspection, no-overwrite and cancellation errors.
    pub fn assemble(
        &self,
        observe: impl FnMut(&Progress),
        cancel: &CancellationScope,
    ) -> Result<AssemblyReport> {
        self.assemble_with(&mut AssemblySession::default(), observe, cancel)
    }

    const fn sampling(&self) -> Option<MaterialSampling> {
        match self.input {
            AssemblyInput::Decoded { .. } => Some(MaterialSampling::Vertex),
            AssemblyInput::Volume { .. } => Some(MaterialSampling::Volume),
            AssemblyInput::Glb(_) => None,
        }
    }
    fn audit(
        &self,
        bytes: &[u8],
        publish: &mut impl FnMut(&mut Progress, &str),
        cancel: &CancellationScope,
    ) -> Result<Inspection> {
        let output = Asset::decode(bytes, cancel)?;
        if self.reduction != Reduction::Checked && self.uv_mode != UvMode::Pec {
            return output.inspect(cancel);
        }
        let mut pulse = Progress::default();
        output.inspect_overlaps(
            |p| {
                pulse.items_done = p.items_done;
                pulse.items_total = p.items_total;
                pulse.eta_basis = p.eta_basis;
                publish(&mut pulse, &p.phase);
            },
            cancel,
        )
    }
    fn refine_surface(
        &self,
        mesh: &mut Surface,
        projection: &Projection<'_>,
        step: f32,
        details: &mut PostprocessReport,
        cancel: &CancellationScope,
    ) -> Result<()> {
        let checked = self.reduction == Reduction::Checked;
        let rejected = mesh.refine(projection, step, checked, cancel)?;
        if checked {
            details.rejected_projections = Some(rejected);
        }
        Ok(())
    }

    fn prepare_projection<'a>(
        source: &'a Source,
        frame: Option<&'a Frame>,
        session: &'a mut AssemblySession,
        publish: &mut impl FnMut(&mut Progress, &str),
        cancel: &CancellationScope,
    ) -> Result<(Projection<'a>, bool)> {
        let source_triangles = source.mesh.faces.len();
        let mut index = Progress {
            items_total: Some(u64::try_from(source_triangles)?),
            ..Progress::default()
        };
        let reused_index = session.matches(source, frame.is_some());
        if reused_index {
            publish(&mut Progress::default(), "Reusing source index");
        } else {
            publish(&mut index, "Indexing source triangles");
        }
        let mut last = Instant::now();
        let projection = Projection::new(
            source,
            frame,
            session,
            |done| {
                if done == source_triangles || last.elapsed() >= Duration::from_millis(400) {
                    index.items_done = done as u64;
                    index.eta_basis = AssemblySession::eta(done, source_triangles);
                    publish(&mut index, "Indexing source triangles");
                    last = Instant::now();
                }
            },
            cancel,
        )?;
        Ok((projection, reused_index))
    }

    fn prepare_surface(
        &self,
        source: &Surface,
        projection: &mut Projection<'_>,
        publish: &mut impl FnMut(&mut Progress, &str),
        cancel: &CancellationScope,
    ) -> Result<WorkingSurface> {
        let recipe = Recipe::for_request(self);
        if let Some(saved) = &projection.session.reduced
            && Some(saved.recipe) == recipe
        {
            publish(&mut Progress::default(), "Reusing reduced surface");
            cancel.bail_if_cancelled()?;
            let mesh = saved.mesh.clone();
            cancel.bail_if_cancelled()?;
            return Ok(WorkingSurface {
                mesh,
                details: saved.details,
                reused: true,
                pending: None,
            });
        }
        projection.session.reduced = None;
        let (mut mesh, step, mut details) =
            self.surface(source, projection.session, &mut *publish, cancel)?;
        if let Some(step) = step {
            publish(&mut Progress::default(), "Projecting reduced geometry");
            self.refine_surface(&mut mesh, projection, step, &mut details, cancel)?;
        }
        cancel.bail_if_cancelled()?;
        let pending = recipe.and_then(|key| ReducedSurface::capture(key, &mesh, details));
        Ok(WorkingSurface {
            mesh,
            details,
            reused: false,
            pending,
        })
    }

    /// Reuse an index and reduced surface across revisions of verified source geometry.
    /// # Errors
    /// As for [`Self::assemble`]. A changed input is validated and reindexed.
    pub fn assemble_with(
        &self,
        session: &mut AssemblySession,
        mut observe: impl FnMut(&Progress),
        cancel: &CancellationScope,
    ) -> Result<AssemblyReport> {
        let started = Instant::now();
        cancel.bail_if_cancelled()?;
        self.validate()?;
        let mut progress = Progress::default();
        let mut clock = ExportClock::default();
        let mut publish = |progress: &mut Progress, phase: &str| {
            clock.observe(phase, progress, started.elapsed());
            observe(progress);
        };
        publish(&mut progress, "Validating source");
        let mut source = Source::read(&self.input, cancel)?;
        let frame = self.coordinate_frame(&mut source.mesh, cancel)?;
        let source_triangles = source.mesh.faces.len();
        let (mut projection, reused_index) =
            Self::prepare_projection(&source, frame.as_ref(), session, &mut publish, cancel)?;
        let WorkingSurface {
            mut mesh,
            details: mut postprocess,
            reused: reused_surface,
            pending,
        } = self.prepare_surface(&source.mesh, &mut projection, &mut publish, cancel)?;
        postprocess.material_sampling = self.sampling();
        publish(&mut progress, "Packing texture charts");
        progress.items_total = Some(u64::try_from(mesh.faces.len())?);
        let atlas = Atlas::bake(
            &mesh,
            &projection,
            self.texture,
            self.uv_mode,
            |done| {
                progress.items_done = done as u64;
                publish(&mut progress, "Baking materials");
            },
            cancel,
        )?;
        let charts = atlas.charts;
        postprocess.uv = atlas.report;
        drop(source);
        if let Some(frame) = frame {
            frame.restore(&mut mesh, cancel)?;
        }
        // Encoding, inspection and writing have independent counters.
        // Preserve the finished bake for the overall completion receipt.
        let mut output_phase = Progress::default();
        publish(&mut output_phase, "Encoding GLB");
        let data = glb::encode(&mesh, &atlas, cancel)?;
        drop(atlas);
        drop(mesh);
        progress.bytes_total = Some(u64::try_from(data.len())?);
        publish(&mut output_phase, "Inspecting GLB");
        let inspection = self.audit(&data, &mut publish, cancel)?;
        output_phase.bytes_total = progress.bytes_total;
        publish(&mut output_phase, "Hashing GLB");
        let sha256 = file_io::digest(&data, cancel)?;
        publish(&mut output_phase, "Writing GLB");
        let output = file_io::write_new(&self.output, &data, cancel)?;
        if let Some(surface) = pending {
            session.reduced = Some(surface);
        }
        progress.bytes_done = u64::try_from(data.len())?;
        "Complete".clone_into(&mut progress.phase);
        let elapsed = started.elapsed();
        let export_timing = clock.finish(elapsed);
        progress.measure(elapsed);
        observe(&progress);
        Ok(AssemblyReport {
            export_timing,
            reused_index,
            reused_surface,
            volume_sampling: matches!(self.input, AssemblyInput::Volume { .. }),
            source_triangles,
            extracted_triangles: postprocess.input_triangles,
            postprocess,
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
