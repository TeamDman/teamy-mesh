use super::AssemblySession;
use super::ContourDelta;
use super::PostprocessReport;
use super::SignedDistanceDelta;
use super::SurfaceDistance;
use super::closing::Closing;
use super::surface::Surface;
use crate::sdk::Contour;
use crate::sdk::Postprocess;
use eyre::Result;
use facet::Facet;
use teamy_cancellation::CancellationScope;

/// Independent reconstruction from the captured raw decoder geometry.
/// Compare the signed field before extracting a new surface. Sample
/// distances after trimming and smoothing, before either reduction.
#[derive(Debug, Clone, PartialEq, Facet)]
pub struct ClosingComparison {
    pub field: SignedDistanceDelta,
    pub cleanup: PostprocessReport,
    pub ordered: ContourDelta,
    pub closing_to_reference: SurfaceDistance,
    pub reference_to_closing: SurfaceDistance,
}

impl ClosingComparison {
    pub(super) fn measure(
        source: &Surface,
        index: &AssemblySession,
        expected: &[f32],
        reference: &Surface,
        cancel: &CancellationScope,
    ) -> Result<Self> {
        let grid = Closing::from_surface(source, index, 128, |_, _| {}, cancel)?;
        Self::from_grid(&grid, Some(Contour::Closing), expected, reference, cancel)
    }

    pub(super) fn from_grid(
        grid: &Closing,
        contour: Option<Contour>,
        expected: &[f32],
        reference: &Surface,
        cancel: &CancellationScope,
    ) -> Result<Self> {
        let field = SignedDistanceDelta::measure(expected, &grid.values, cancel)?;
        let mut mesh = grid.surface(cancel)?;
        let mut cleanup = mesh.postprocess(Postprocess::TrimSmooth, |_, _| {}, cancel)?;
        cleanup.contour = contour;
        let ordered = ContourDelta::compare(reference, &mesh, false, cancel)?;
        let closing_to_reference = SurfaceDistance::measure(&mesh, reference, cancel)?;
        let reference_to_closing = SurfaceDistance::measure(reference, &mesh, cancel)?;
        Ok(Self {
            field,
            cleanup,
            ordered,
            closing_to_reference,
            reference_to_closing,
        })
    }
}
