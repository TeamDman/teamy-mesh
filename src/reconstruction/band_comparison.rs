//! Evaluate the eight-centroid path on the unpacked decoder surface.
//! Recorded values are used for comparison only, never to steer the fit.
use super::AssemblySession;
use super::ClosingComparison;
use super::ContourDelta;
use super::closing::Closing;
use super::surface::Surface;
use crate::reference::SolidObservation;
use crate::sdk::Contour;
use eyre::Result;
use facet::Facet;
use teamy_cancellation::CancellationScope;

/// Component counts compare buffers in their original order. Missing
/// comparisons indicate the two input arrays had different lengths.
#[derive(Debug, Clone, PartialEq, Facet)]
pub struct BandComparison {
    pub changed_closest_components: usize,
    pub peak_closest_error: f32,
    pub changed_shell_components: Option<usize>,
    pub changed_site_components: Option<usize>,
    pub band_differences: u32,
    pub dual: ContourDelta,
    pub split: ContourDelta,
    pub reconstruction: ClosingComparison,
}

impl BandComparison {
    pub(super) fn measure(
        data: &SolidObservation,
        source: &Surface,
        index: &mut AssemblySession,
        expected: &[f32],
        stages: [&Surface; 3],
        cancel: &CancellationScope,
    ) -> Result<Self> {
        index.with_band(source, Closing::pitch_for(128)?, cancel, |mesh, nearest| {
            Self::compare(data, mesh, nearest, expected, stages, cancel)
        })
    }

    fn compare(
        data: &SolidObservation,
        source: &Surface,
        index: &AssemblySession,
        expected: &[f32],
        stages: [&Surface; 3],
        cancel: &CancellationScope,
    ) -> Result<Self> {
        let mut changed_closest_components = 0;
        let mut peak_closest_error = 0_f32;
        for (i, (&q, &reference)) in data.shell.iter().zip(&data.closest).enumerate() {
            if i.is_multiple_of(512) {
                cancel.bail_if_cancelled()?;
            }
            let hit = index.on_surface(source, q, cancel)?;
            for (a, b) in hit.into_iter().zip(reference) {
                changed_closest_components += usize::from(a.to_bits() != b.to_bits());
                peak_closest_error = peak_closest_error.max((a - b).abs());
            }
        }
        let mut changed_shell_components = None;
        let mut changed_site_components = None;
        let (grid, report) = Closing::reconstruct_solid(
            source,
            index,
            128,
            |_, _| {},
            |shell, sites| {
                if shell.len() == data.shell.len() {
                    let mut count = 0;
                    for (i, (a, b)) in shell
                        .iter()
                        .flatten()
                        .zip(data.shell.iter().flatten())
                        .enumerate()
                    {
                        if i.is_multiple_of(16384) {
                            cancel.bail_if_cancelled()?;
                        }
                        count += usize::from(a.to_bits() != b.to_bits());
                    }
                    changed_shell_components = Some(count);
                }
                if sites.len() == data.sites.len() {
                    changed_site_components = Some(
                        sites
                            .iter()
                            .flatten()
                            .zip(data.sites.iter().flatten())
                            .filter(|(a, b)| a.to_bits() != b.to_bits())
                            .count(),
                    );
                }
                Ok(())
            },
            cancel,
        )?;
        let [raw, separated, cleaned] = stages;
        let mut mesh = grid.contour(cancel)?;
        let dual = ContourDelta::compare(raw, &mesh, true, cancel)?;
        mesh.separate_sheets(cancel)?;
        let split = ContourDelta::compare(separated, &mesh, false, cancel)?;
        let mut reconstruction =
            ClosingComparison::from_grid(&grid, Some(Contour::Band), expected, cleaned, cancel)?;
        reconstruction.cleanup.solid = Some(report);
        let mut band_differences = 0;
        for (i, (&a, &b)) in expected.iter().zip(&grid.values).enumerate() {
            if i.is_multiple_of(16384) {
                cancel.bail_if_cancelled()?;
            }
            if a != 0. && a.abs() <= reconstruction.field.band_width && a.to_bits() != b.to_bits() {
                band_differences += 1;
            }
        }
        Ok(Self {
            changed_closest_components,
            peak_closest_error,
            changed_shell_components,
            changed_site_components,
            band_differences,
            dual,
            split,
            reconstruction,
        })
    }
}
