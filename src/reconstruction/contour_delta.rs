use super::surface::Surface;
use eyre::Result;
use facet::Facet;
use teamy_cancellation::CancellationScope;

/// Ordered buffer comparisons. Component errors require corresponding
/// vertex IDs. Distances between unrelated simplifications are separate.
#[derive(Debug, Clone, PartialEq, Facet)]
pub struct ContourDelta {
    pub reference_points: usize,
    pub native_points: usize,
    pub reference_triangles: usize,
    pub native_triangles: usize,
    pub changed_triangles: Option<usize>,
    pub changed_components: Option<usize>,
    pub component_rmse: Option<f64>,
    pub peak_component_error: Option<f32>,
    pub exact: bool,
}

impl ContourDelta {
    pub(super) fn compare(
        reference: &Surface,
        native: &Surface,
        stable_ids: bool,
        cancel: &CancellationScope,
    ) -> Result<Self> {
        cancel.bail_if_cancelled()?;
        let reference_points = reference.points.len();
        let native_points = native.points.len();
        let reference_triangles = reference.faces.len();
        let native_triangles = native.faces.len();
        let mut changed_triangles = None;
        if reference_triangles == native_triangles {
            let mut changed = 0;
            for (i, (a, b)) in reference.faces.iter().zip(&native.faces).enumerate() {
                if i.is_multiple_of(8192) {
                    cancel.bail_if_cancelled()?;
                }
                changed += usize::from(a != b);
            }
            changed_triangles = Some(changed);
        }
        let mut result = Self {
            reference_points,
            native_points,
            reference_triangles,
            native_triangles,
            changed_triangles,
            changed_components: None,
            component_rmse: None,
            peak_component_error: None,
            exact: false,
        };
        if reference_points == native_points
            && reference_points > 0
            && (stable_ids || changed_triangles == Some(0))
        {
            let mut sum = 0.;
            let mut peak = 0_f32;
            let mut changed = 0;
            for (i, (a, b)) in reference
                .points
                .iter()
                .flatten()
                .zip(native.points.iter().flatten())
                .enumerate()
            {
                if i.is_multiple_of(8192) {
                    cancel.bail_if_cancelled()?;
                }
                let delta = f64::from(*a) - f64::from(*b);
                sum += delta * delta;
                peak = peak.max((a - b).abs());
                changed += usize::from(a.to_bits() != b.to_bits());
            }
            result.changed_components = Some(changed);
            result.component_rmse =
                Some((sum / f64::from(u32::try_from(3 * reference_points)?)).sqrt());
            result.peak_component_error = Some(peak);
            result.exact = changed == 0 && changed_triangles == Some(0);
        }
        Ok(result)
    }
}
