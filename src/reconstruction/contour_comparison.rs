use super::AssemblySession;
use super::BandComparison;
use super::ClosingComparison;
use super::ContourDelta;
use super::MidpointRound;
use super::PostprocessReport;
use super::SolidComparison;
use super::SolidFieldComparison;
use super::SurfaceDistance;
use super::closing::Closing;
use super::dual::Dual;
use super::surface::Surface;
use crate::reference::CONTOUR_SCALE;
use crate::reference::ContourGeometry;
use crate::reference::ContourObservation;
use crate::reference::SolidObservation;
use crate::sdk::Contour;
use crate::sdk::Postprocess;
use eyre::Result;
use facet::Facet;
use std::path::Path;
use teamy_cancellation::CancellationScope;

/// Replay export operators on their recorded inputs, then chain the
/// first three starting from the original signed field. No device load.
#[derive(Debug, Clone, PartialEq, Facet)]
pub struct ContourComparison {
    pub reference_glb_sha256: String,
    pub voxels: usize,
    pub corners: usize,
    /// Original serial CPU centroid and norm.
    pub dual: ContourDelta,
    /// Same field with the four-way centroid and device norm order.
    #[facet(default,skip_serializing_if=Option::is_none)]
    pub device_dual: Option<ContourDelta>,
    #[facet(default,skip_serializing_if=Option::is_none)]
    pub device_split: Option<ContourDelta>,
    #[facet(default,skip_serializing_if=Option::is_none)]
    pub device_from_field: Option<ContourDelta>,
    pub split: ContourDelta,
    pub cleanup: ContourDelta,
    pub cleanup_report: PostprocessReport,
    pub from_field: ContourDelta,
    pub closing: Option<ClosingComparison>,
    /// Fully reconstructed Delaunay field from raw decoder geometry.
    #[facet(default,skip_serializing_if=Option::is_none)]
    pub solid: Option<ClosingComparison>,
    #[facet(default,skip_serializing_if=Option::is_none)]
    pub partition: Option<SolidComparison>,
    #[facet(default,skip_serializing_if=Option::is_none)]
    pub partition_field: Option<SolidFieldComparison>,
    /// Eight-neighbor projection evaluated independently from the decoder.
    #[facet(default,skip_serializing_if=Option::is_none)]
    pub band: Option<BandComparison>,
    pub midpoint_rounds: Vec<MidpointRound>,
    pub midpoint: ContourDelta,
    pub midpoint_to_reference: SurfaceDistance,
    pub reference_to_midpoint: SurfaceDistance,
    pub reduction: ContourDelta,
    pub reduction_to_reference: SurfaceDistance,
    pub reference_to_reduction: SurfaceDistance,
}

impl From<ContourGeometry> for Surface {
    fn from(value: ContourGeometry) -> Self {
        Self {
            points: value.points,
            faces: value.faces,
        }
    }
}

fn clean(mesh: &mut Surface, cancel: &CancellationScope) -> Result<PostprocessReport> {
    let mut report = mesh.postprocess(Postprocess::TrimSmooth, |_, _| {}, cancel)?;
    report.contour = Some(Contour::Dual);
    Ok(report)
}

fn replay<const DEVICE: bool>(
    voxels: &[bool],
    field: &[f32],
    [raw, split, cleaned]: [&Surface; 3],
    cancel: &CancellationScope,
) -> Result<[ContourDelta; 3]> {
    let include = |i: usize| voxels[i];
    let sample = |i: usize| field[i];
    let world = |coord: [f32; 3]| coord.map(|c| (c / 128. - 0.5) * CONTOUR_SCALE);
    let mut mesh = if DEVICE {
        Dual::device(129, include, sample, world, cancel)?
    } else {
        Dual::extract(129, include, sample, world, cancel)?
    };
    let dual = ContourDelta::compare(raw, &mesh, true, cancel)?;
    mesh.separate_sheets(cancel)?;
    let split = ContourDelta::compare(split, &mesh, false, cancel)?;
    let _ = clean(&mut mesh, cancel)?;
    Ok([
        dual,
        split,
        ContourDelta::compare(cleaned, &mesh, false, cancel)?,
    ])
}

#[derive(Default)]
struct Rebuilt {
    closing: Option<ClosingComparison>,
    solid: Option<ClosingComparison>,
    band: Option<BandComparison>,
    partition_field: Option<SolidFieldComparison>,
}

fn rebuild(
    geometry: ContourGeometry,
    record: Option<&SolidObservation>,
    field: &[f32],
    stages: [&Surface; 3],
    cancel: &CancellationScope,
) -> Result<Rebuilt> {
    let source = Surface::from(geometry);
    let mut index = AssemblySession::for_mesh(&source, |_| {}, cancel)?;
    let closing = Some(ClosingComparison::measure(
        &source, &index, field, stages[2], cancel,
    )?);
    let partition_field = record
        .map(|state| {
            SolidFieldComparison::measure(state, &source, &index, field, stages[2], cancel)
        })
        .transpose()?;
    let (grid, report) = Closing::solid(&source, &index, 128, |_, _| {}, cancel)?;
    let mut summary =
        ClosingComparison::from_grid(&grid, Some(Contour::Solid), field, stages[2], cancel)?;
    summary.cleanup.solid = Some(report);
    drop(grid);
    let band = record
        .map(|state| BandComparison::measure(state, &source, &mut index, field, stages, cancel))
        .transpose()?;
    Ok(Rebuilt {
        closing,
        solid: Some(summary),
        band,
        partition_field,
    })
}

impl ContourComparison {
    /// # Errors
    /// Rejects incomplete, changed or out-of-bounds observations, unsafe
    /// geometry, missing model output, non-finite data and cancellation.
    pub fn measure(reference: &Path, cancel: &CancellationScope) -> Result<Self> {
        Self::run(reference, None, cancel)
    }

    /// Replay the same stages and also build a signed field from the
    /// matching pre-export decoder capture, independently of the observed field.
    /// # Errors
    /// In addition to the checks in [`Self::measure`], both captures must
    /// have identical terminal tensors and the same qualified grid frame.
    pub fn with_decoders(
        reference: &Path,
        decoders: &Path,
        cancel: &CancellationScope,
    ) -> Result<Self> {
        Self::run(reference, Some(decoders), cancel)
    }

    fn run(reference: &Path, decoders: Option<&Path>, cancel: &CancellationScope) -> Result<Self> {
        let recording = ContourObservation::read(reference, cancel)?;
        let partition = recording
            .partition
            .as_ref()
            .map(|graph| SolidComparison::measure(graph, cancel))
            .transpose()?;
        let source = decoders
            .map(|path| recording.raw_surface(path, cancel))
            .transpose()?;
        let [mut raw, mut split_ref, mut cleaned, reduced] = recording.stages.map(Surface::from);
        let stages = [&raw, &split_ref, &cleaned];
        let [device_dual, device_split, device_from_field] =
            replay::<true>(&recording.voxels, &recording.field, stages, cancel)?;
        let [dual, _, from_field] =
            replay::<false>(&recording.voxels, &recording.field, stages, cancel)?;
        let rebuilt = source
            .map(|geometry| {
                rebuild(
                    geometry,
                    recording.partition.as_ref(),
                    &recording.field,
                    stages,
                    cancel,
                )
            })
            .transpose()?
            .unwrap_or_default();
        raw.separate_sheets(cancel)?;
        let split = ContourDelta::compare(&split_ref, &raw, false, cancel)?;
        let cleanup_report = clean(&mut split_ref, cancel)?;
        let cleanup = ContourDelta::compare(&cleaned, &split_ref, false, cancel)?;
        let mut parallel = Surface {
            faces: cleaned.faces.clone(),
            points: cleaned.points.clone(),
        };
        let midpoint_rounds = parallel.midpoint(20_000, |_| {}, cancel)?;
        let midpoint = ContourDelta::compare(&reduced, &parallel, false, cancel)?;
        let midpoint_to_reference = SurfaceDistance::measure(&parallel, &reduced, cancel)?;
        let reference_to_midpoint = SurfaceDistance::measure(&reduced, &parallel, cancel)?;
        cleaned.reduce(20_000, false, |_| {}, cancel)?;
        let reduction = ContourDelta::compare(&reduced, &cleaned, false, cancel)?;
        let reduction_to_reference = SurfaceDistance::measure(&cleaned, &reduced, cancel)?;
        let reference_to_reduction = SurfaceDistance::measure(&reduced, &cleaned, cancel)?;
        Ok(Self {
            reference_glb_sha256: recording.reference_glb_sha256,
            voxels: recording
                .voxels
                .into_iter()
                .filter(|active| *active)
                .count(),
            corners: recording.corners,
            dual,
            device_dual: Some(device_dual),
            device_split: Some(device_split),
            device_from_field: Some(device_from_field),
            split,
            cleanup,
            cleanup_report,
            from_field,
            closing: rebuilt.closing,
            solid: rebuilt.solid,
            band: rebuilt.band,
            partition,
            partition_field: rebuilt.partition_field,
            reduction,
            midpoint_rounds,
            midpoint,
            midpoint_to_reference,
            reference_to_midpoint,
            reduction_to_reference,
            reference_to_reduction,
        })
    }
}
