//! Compare the pinned synthetic trajectory one step at a time. CPU reference
//! packets carry their predecessor digest. Each native descriptor travels with
//! its own adjacent little-endian tensor, device and input identities.
mod cells;
mod difference;
mod packet;

use super::TraceMetrics;
use crate::file_io;
use crate::model::SampleCheckpoint;
use crate::model::Schedule;
use crate::model::Stage;
use crate::sdk::Variant;
use cells::Cells;
pub use difference::FlowDifference;
use difference::Locations;
use eyre::Result;
use eyre::ensure;
use facet::Facet;
use std::path::Path;
use teamy_cancellation::CancellationScope;

const RMS_LIMIT: f64 = 0.00002;
const ABSOLUTE_LIMIT: f64 = 0.0005;

/// Same numerical acceptance criteria as the independent comparison script.
/// Prefix reports expose both completeness and the result for the chosen steps.
#[derive(Debug, Facet, PartialEq)]
pub struct FlowComparison {
    pub schedule: Schedule,
    pub cuda: bool,
    pub tokens: usize,
    pub side: usize,
    pub rms_limit: f64,
    pub absolute_limit: f64,
    pub total_reference_seconds: f64,
    pub steps: Vec<FlowStepComparison>,
    pub complete: bool,
    pub passed: bool,
}

/// Per-step statistics. The structure network uses eight active channels.
/// For sparse networks all channels are active. Locations are in mask order.
#[derive(Debug, Facet, PartialEq)]
pub struct FlowStepComparison {
    pub completed: usize,
    pub reference_sha256: String,
    pub native_sha256: String,
    pub reference_seconds: f64,
    pub values: TraceMetrics,
    pub active_rmse: f64,
    pub components_over_limit: usize,
    pub cells_over_limit: usize,
    pub first_cell_over_limit: Option<[usize; 3]>,
    pub last_cell_over_limit: Option<[usize; 3]>,
    pub peak: Option<FlowDifference>,
    pub passed: bool,
}

impl FlowComparison {
    /// Compare all retained steps of one caddy stage or a requested prefix.
    /// The sparse stages require the exact binary grid used at inference.
    /// Numerical mismatches are returned as failed measurements.
    ///
    /// # Errors
    /// Returns input, chain, schedule, device, nonfinite value, I/O and
    /// cancellation failures. An interrupted step cannot be compared.
    pub fn measure(
        reference: &Path,
        native: &Path,
        occupancy: Option<&Path>,
        through: Option<usize>,
        cancel: &CancellationScope,
    ) -> Result<Self> {
        cancel.bail_if_cancelled()?;
        let first = descriptor(native, 1, cancel)?;
        let schedule = Schedule::new(first.stage, Variant::Turbo, 42)?;
        let end = through.unwrap_or(schedule.steps.len());
        ensure!(
            (1..=schedule.steps.len()).contains(&end),
            "Invalid final step"
        );
        let cells = Cells::load(&first, &schedule, occupancy, cancel)?;
        let mut steps = Vec::with_capacity(end);
        let mut prior = None;
        for number in 1..=end {
            cancel.bail_if_cancelled()?;
            let current = descriptor(native, number, cancel)?;
            let expected = SampleCheckpoint {
                completed: number,
                latent_sha256: current.latent_sha256.clone(),
                ..first.clone()
            };
            ensure!(
                current == expected,
                "Different native recipe at step {number}"
            );
            let file = native.join(format!("step-{number:02}.f32"));
            let length = first.tokens * 32 * 4;
            let actual = file_io::read_limited(&file, length, cancel)?;
            ensure!(
                actual.len() == length
                    && file_io::digest(&actual, cancel)? == current.latent_sha256,
                "Invalid native payload at step {number}"
            );
            let (head, control) =
                packet::read(reference, &current, &schedule, prior.as_ref(), cancel)?;
            let measurement =
                FlowStepComparison::compare(&current, &head, &control, &actual, &cells, cancel)?;
            steps.push(measurement);
            prior = Some(head);
        }
        let total_reference_seconds = steps.iter().map(|s| s.reference_seconds).sum::<f64>();
        ensure!(
            total_reference_seconds.is_finite(),
            "Invalid accumulated duration"
        );
        Ok(Self {
            cuda: first.cuda,
            tokens: first.tokens,
            side: cells.side,
            complete: end == schedule.steps.len(),
            passed: steps.iter().all(|s| s.passed),
            schedule,
            total_reference_seconds,
            steps,
            rms_limit: RMS_LIMIT,
            absolute_limit: ABSOLUTE_LIMIT,
        })
    }
}

fn descriptor(
    native: &Path,
    number: usize,
    cancel: &CancellationScope,
) -> Result<SampleCheckpoint> {
    let path = native.join(format!("step-{number:02}.json"));
    Ok(facet_json::from_slice(&file_io::read_limited(
        &path, 8192, cancel,
    )?)?)
}

impl FlowStepComparison {
    fn compare(
        native: &SampleCheckpoint,
        header: &packet::Header,
        control: &[u8],
        actual: &[u8],
        cells: &Cells,
        cancel: &CancellationScope,
    ) -> Result<Self> {
        let values = TraceMetrics::dense("latent", control, actual, cancel)?;
        let active_rmse = if native.stage == Stage::Structure {
            let len = 8 * native.tokens * 4;
            TraceMetrics::dense("active", &control[..len], &actual[..len], cancel)?.rmse
        } else {
            values.rmse
        };
        let locations = Locations::locate(cells, control, actual, cancel)?;
        let passed = values.rmse <= RMS_LIMIT
            && active_rmse <= RMS_LIMIT
            && values.peak_absolute_error <= ABSOLUTE_LIMIT;
        Ok(Self {
            completed: native.completed,
            reference_sha256: header.latent.clone(),
            native_sha256: native.latent_sha256.clone(),
            reference_seconds: header.seconds,
            values,
            active_rmse,
            components_over_limit: locations.count,
            cells_over_limit: locations.affected,
            first_cell_over_limit: locations.first,
            last_cell_over_limit: locations.last,
            peak: locations.peak,
            passed,
        })
    }
}
