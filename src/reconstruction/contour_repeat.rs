//! Paired, instrumented export comparison with no model load.
use super::ContourDelta;
use super::SurfaceDistance;
use super::surface::Surface;
use crate::reference::ContourObservation;
use eyre::Result;
use eyre::ensure;
use facet::Facet;
use std::path::Path;
use teamy_cancellation::CancellationScope;

/// Compare two exports of one recorded decoder payload. In each ordered
/// delta the native side names the second capture. The bidirectional
/// distances remain meaningful even when reduction renumbers vertices.
#[derive(Debug, Clone, PartialEq, Facet)]
pub struct ContourRepeat {
    pub reference_glb_sha256: String,
    pub peer_glb_sha256: String,
    pub replayed_decoders_sha256: String,
    pub changed_voxels: usize,
    pub changed_samples: usize,
    pub dual: ContourDelta,
    pub split: ContourDelta,
    pub cleanup: ContourDelta,
    pub reduced: ContourDelta,
    pub cleanup_to_peer: SurfaceDistance,
    pub peer_to_cleanup: SurfaceDistance,
    pub reduced_to_peer: SurfaceDistance,
    pub peer_to_reduced: SurfaceDistance,
}

fn changes<T: Copy>(
    left: &[T],
    right: &[T],
    different: impl Fn(T, T) -> bool,
    cancel: &CancellationScope,
) -> Result<usize> {
    ensure!(left.len() == right.len(), "Mismatched contour grids");
    let mut count = 0;
    for (i, (&a, &b)) in left.iter().zip(right).enumerate() {
        if i.is_multiple_of(8192) {
            cancel.bail_if_cancelled()?;
        }
        count += usize::from(different(a, b));
    }
    Ok(count)
}

impl ContourRepeat {
    /// Read and verify two weight-free synthetic contour captures.
    /// # Errors
    /// Rejects damaged observations, mismatched neural inputs, captures
    /// without the decoder replay digest and cancelled measurements.
    pub fn measure(reference: &Path, peer: &Path, cancel: &CancellationScope) -> Result<Self> {
        let first = ContourObservation::read(reference, cancel)?;
        let second = ContourObservation::read(peer, cancel)?;
        let replayed_decoders_sha256 = first.common_replay(&second)?;
        let [raw, split, smoothed, reduced] = first.stages.map(Surface::from);
        let [peer_raw, peer_split, peer_smoothed, peer_reduced] = second.stages.map(Surface::from);
        Ok(Self {
            reference_glb_sha256: first.reference_glb_sha256,
            peer_glb_sha256: second.reference_glb_sha256,
            replayed_decoders_sha256,
            changed_voxels: changes(&first.voxels, &second.voxels, |x, y| x != y, cancel)?,
            changed_samples: changes(
                &first.field,
                &second.field,
                |x, y| x.to_bits() != y.to_bits(),
                cancel,
            )?,
            dual: ContourDelta::compare(&raw, &peer_raw, false, cancel)?,
            split: ContourDelta::compare(&split, &peer_split, false, cancel)?,
            cleanup: ContourDelta::compare(&smoothed, &peer_smoothed, false, cancel)?,
            reduced: ContourDelta::compare(&reduced, &peer_reduced, false, cancel)?,
            cleanup_to_peer: SurfaceDistance::measure(&smoothed, &peer_smoothed, cancel)?,
            peer_to_cleanup: SurfaceDistance::measure(&peer_smoothed, &smoothed, cancel)?,
            reduced_to_peer: SurfaceDistance::measure(&reduced, &peer_reduced, cancel)?,
            peer_to_reduced: SurfaceDistance::measure(&peer_reduced, &reduced, cancel)?,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use teamy_cancellation::CancellationToken;

    #[test]
    fn changed_values_check_shape_and_cancellation() -> Result<()> {
        CancellationToken::new().with_scope(|cancel| -> Result<()> {
            let diff = |l: f32, r: f32| l.to_bits() != r.to_bits();
            assert_eq!(changes(&[0., 1., 2.], &[-0., 1., 2.], diff, &cancel)?, 1);
            let _ = changes(&[0.], &[1., 2.], diff, &cancel).expect_err("different frame shapes");
            cancel.request_cancel("stop in grid");
            let _ = changes(&[0.], &[0.], diff, &cancel).expect_err("cancelled");
            Ok(())
        })
    }
}
