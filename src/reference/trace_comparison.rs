use super::caddy_trace::CaddyTrace;
use super::caddy_trace::SOURCE;
use super::grid_overlap::GridOverlap;
use super::grid_overlap::Mapping;
use super::machine::IMAGE;
use super::native_run::NativeRun;
use super::trace_metrics::TraceMetrics;
use super::trace_set::TraceSet;
use crate::file_io;
use crate::model::Precision;
use crate::sdk::Settings;
use eyre::Result;
use eyre::ensure;
use facet::Facet;
use std::path::Path;
use teamy_cancellation::CancellationScope;

/// A diagnostic comparison with one cold production prediction. No statistical
/// threshold is inferred from a single input or from the isolated CPU tests.
#[derive(Debug, Facet, PartialEq)]
pub struct TraceComparison {
    pub source_sha256: String,
    pub reference_glb_sha256: String,
    pub cuda_flow: bool,
    pub native_precision: Precision,
    pub grid_32: GridOverlap,
    pub grid_64: GridOverlap,
    pub tensors: Vec<TraceMetrics>,
}

impl TraceComparison {
    /// Compare a verified reference capture and the probe files retained by a
    /// complete synthetic native worker. Both folders are read-only inputs.
    ///
    /// # Errors
    /// Rejects mismatched recipes, digests, shapes, nonfinite values, incomplete
    /// files, disjoint sparse masks and cancellation.
    pub fn measure(reference: &Path, probes: &Path, cancel: &CancellationScope) -> Result<Self> {
        let (reference_glb_sha256, reference_data) = capture(reference, cancel)?;
        let native = NativeRun::read(probes, cancel)?;
        let grid_32 =
            GridOverlap::align(32, reference_data.bytes(3), &native.occupancy_32, cancel)?;
        let grid_64 =
            GridOverlap::align(64, reference_data.bytes(5), &native.occupancy_64, cancel)?;
        let tensors = compare_fields(&reference_data, &native, &grid_32, &grid_64, cancel)?;
        Ok(Self {
            source_sha256: SOURCE.to_owned(),
            reference_glb_sha256,
            cuda_flow: native.cuda,
            native_precision: native.precision,
            grid_32: grid_32.0,
            grid_64: grid_64.0,
            tensors,
        })
    }
}

fn compare_fields(
    reference: &TraceSet,
    native: &NativeRun,
    coarse: &Mapping,
    fine: &Mapping,
    cancel: &CancellationScope,
) -> Result<Vec<TraceMetrics>> {
    let structure = reference.bytes(2);
    let active = 8 * 4096 * 4;
    Ok(vec![
        TraceMetrics::dense(
            "conditioning-512",
            reference.bytes(0),
            &native.conditioning_512,
            cancel,
        )?,
        TraceMetrics::dense(
            "conditioning-1024",
            reference.bytes(1),
            &native.conditioning_1024,
            cancel,
        )?,
        TraceMetrics::dense(
            "structure-active",
            &structure[..active],
            &native.structure[..active],
            cancel,
        )?,
        TraceMetrics::dense(
            "structure-padding",
            &structure[active..],
            &native.structure[active..],
            cancel,
        )?,
        TraceMetrics::sparse(
            "shape512",
            reference.bytes(4),
            &native.coarse,
            coarse,
            cancel,
        )?,
        TraceMetrics::sparse("shape1024", reference.bytes(6), &native.fine, fine, cancel)?,
        TraceMetrics::sparse("texture", reference.bytes(7), &native.texture, fine, cancel)?,
    ])
}

pub(super) fn capture(reference: &Path, cancel: &CancellationScope) -> Result<(String, TraceSet)> {
    let (glb, set, _) = capture_with_source(reference, cancel)?;
    Ok((glb, set))
}

pub(super) fn capture_with_source(
    reference: &Path,
    cancel: &CancellationScope,
) -> Result<(String, TraceSet, Option<String>)> {
    let metadata = file_io::read_limited(&reference.join("trace.json"), 1024 * 1024, cancel)?;
    let report: CaddyTrace = facet_json::from_slice(&metadata)?;
    ensure!(
        report.settings == Settings::default()
            && report.source_sha256 == SOURCE
            && report.image_id == IMAGE
            && report.weights_manifest_sha256
                == file_io::digest(include_bytes!("../../reference/weights.json"), cancel)?
            && matches!(report.parts.len(), 8..=10 | 18 | 20 | 30 | 33)
            && (report.parts.len() != 30 || report.replayed_decoders_sha256.is_some())
            && report.replayed_decoders_sha256.as_ref().is_none_or(|hash| {
                matches!(report.parts.len(), 20 | 30) && hash == super::trace_set::ARCHIVE
            }),
        "Unexpected caddy trace recipe"
    );
    let glb = file_io::read_limited(&reference.join("model.glb"), 64 * 1024 * 1024, cancel)?;
    ensure!(
        file_io::digest(&glb, cancel)? == report.glb_sha256,
        "Damaged caddy trace GLB"
    );
    let reference_data = TraceSet::read(reference, report.parts, cancel)?;

    Ok((
        report.glb_sha256,
        reference_data,
        report.replayed_decoders_sha256,
    ))
}
