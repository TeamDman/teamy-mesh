use crate::reference::CONTOUR_SCALE;
use eyre::Result;
use eyre::ensure;
use facet::Facet;
use teamy_cancellation::CancellationScope;

/// The recording is sparse. Zero entries denote missing samples.
/// Signs use every observed corner. Errors use a 1.5-pitch band so
/// the finite support of native distances does not skew far values.
#[derive(Debug, Clone, PartialEq, Facet)]
pub struct SignedDistanceDelta {
    pub recorded_corners: u32,
    pub reference_inside: u32,
    pub native_inside: u32,
    pub different_signs: u32,
    pub inside_iou: Option<f64>,
    pub band_width: f32,
    pub band_samples: u32,
    pub band_rmse: f64,
    pub band_peak: f32,
}

impl SignedDistanceDelta {
    pub(super) fn measure(
        expected: &[f32],
        values: &[f32],
        cancel: &CancellationScope,
    ) -> Result<Self> {
        ensure!(
            expected.len() == values.len() && expected.len() <= 129_usize.pow(3),
            "Unexpected grid size"
        );
        let band_width = 1.5 * CONTOUR_SCALE / 128.;
        let mut recorded_corners = 0;
        let mut reference_inside = 0;
        let mut native_inside = 0;
        let mut different_signs = 0;
        let mut intersection = 0_u32;
        let mut band_samples = 0_u32;
        let mut squared = 0_f64;
        let mut band_peak = 0_f32;
        for (i, (&a, &b)) in expected.iter().zip(values).enumerate() {
            if i.is_multiple_of(8192) {
                cancel.bail_if_cancelled()?;
            }
            if a == 0. {
                continue;
            }
            ensure!(
                a.is_finite() && b.is_finite() && b != 0.,
                "Invalid signed distance"
            );
            recorded_corners += 1;
            reference_inside += u32::from(a < 0.);
            native_inside += u32::from(b < 0.);
            different_signs += u32::from((a < 0.) != (b < 0.));
            intersection += u32::from(a < 0. && b < 0.);
            if a.abs() <= band_width {
                band_samples += 1;
                let delta = (a - b).abs();
                squared += f64::from(delta).powi(2);
                band_peak = band_peak.max(delta);
            }
        }
        ensure!(band_samples > 0, "No recorded corners near the surface");
        let union = intersection + different_signs;
        let inside_iou = (union > 0).then(|| f64::from(intersection) / f64::from(union));
        let band_rmse = (squared / f64::from(band_samples)).sqrt();
        Ok(Self {
            recorded_corners,
            reference_inside,
            native_inside,
            different_signs,
            inside_iou,
            band_width,
            band_samples,
            band_rmse,
            band_peak,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use teamy_cancellation::CancellationToken;

    #[test]
    fn empty_slots_are_excluded_and_far_corners_count_only_for_signs() -> Result<()> {
        CancellationToken::new().with_scope(|cancel| -> Result<()> {
            let delta = SignedDistanceDelta::measure(
                &[0., -0.005, 0.01, -0.06, 0.04],
                &[-0.01, -0.005, -0.01, 0.01, 0.01],
                &cancel,
            )?;
            assert_eq!(delta.recorded_corners, 4);
            assert_eq!(delta.reference_inside, 2);
            assert_eq!(delta.native_inside, 2);
            assert_eq!(delta.different_signs, 2);
            assert_eq!(delta.inside_iou, Some(1. / 3.));
            assert_eq!(delta.band_samples, 2);
            assert!((delta.band_peak - 0.02).abs() < 1e-8);
            assert!((delta.band_rmse - 0.02 / 2_f64.sqrt()).abs() < 1e-8);
            assert_eq!(
                SignedDistanceDelta::measure(&[0.01], &[0.01], &cancel)?.inside_iou,
                None
            );
            let _ = SignedDistanceDelta::measure(&[0.0], &[-0.01], &cancel)
                .expect_err("no measured corners");
            let _ = SignedDistanceDelta::measure(&[0.01], &[f32::NAN], &cancel)
                .expect_err("non-finite distance");
            Ok(())
        })
    }
}
