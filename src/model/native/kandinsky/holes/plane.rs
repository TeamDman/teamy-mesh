//! Project the local loop onto its two principal axes. SVD and geometric
//! checks operate on f64 coordinates. The triangulator takes f32 positions.
use eyre::Result;
use std::array::from_fn;
use tch::Kind;
use tch::Tensor;
use teamy_cancellation::CancellationScope;

pub(super) struct Plane {
    pub xy: Vec<[f64; 2]>,
    origin: [f64; 3],
    offset: [f64; 3],
}

impl Plane {
    pub(super) fn fit(points: &[[f64; 3]], cancel: &CancellationScope) -> Result<Option<Self>> {
        cancel.bail_if_cancelled()?;
        let rows = Tensor::f_from_slice(points.as_flattened())?.f_view([-1, 3])?;
        let mean = rows.f_mean_dim(&[0_i64][..], false, Kind::Double)?;
        let centered = rows.f_sub(&mean)?;
        let (_, singular, axes) = centered.f_svd(true, true)?;
        cancel.bail_if_cancelled()?;
        let minimum = (singular.f_double_value(&[0])? * 1.0e-10_f64).max(1.0e-15_f64);
        if singular.f_double_value(&[1])? <= minimum {
            return Ok(None);
        }
        let xy = centered
            .f_matmul(&axes.f_narrow(1, 0, 2)?)?
            .f_to_kind(Kind::Float)?
            .f_to_kind(Kind::Double)?
            .f_contiguous()?;
        let mut positions = vec![[0_f64; 2]; points.len()];
        xy.f_copy_data(positions.as_flattened_mut(), xy.numel())?;
        let mut origin = [0_f64; 3];
        mean.f_copy_data(&mut origin, 3)?;
        let mut bounds = [[0_f64; 3]; 2];
        for (slot, values) in [&rows.f_min_dim(0, false)?.0, &rows.f_max_dim(0, false)?.0]
            .into_iter()
            .enumerate()
        {
            values.f_copy_data(&mut bounds[slot], 3)?;
        }
        let scale = (0..3)
            .map(|k| (bounds[1][k] - bounds[0][k]).powi(2))
            .sum::<f64>()
            .sqrt()
            .max(1.0e-15_f64);
        let mut basis = [[0_f64; 3]; 3];
        axes.f_contiguous()?
            .f_copy_data(basis.as_flattened_mut(), 9)?;
        let offset = from_fn(|i| scale * (basis[i][0] + 0.618_033_988_75 * basis[i][1]));
        Ok(Some(Self {
            xy: positions,
            origin,
            offset,
        }))
    }

    #[expect(
        clippy::cast_possible_truncation,
        reason = "Only representable f32 fan centers can be appended to a decoder surface"
    )]
    pub(super) fn candidate(&self, dist: f64) -> [f32; 3] {
        from_fn(|i| (self.origin[i] + dist * self.offset[i]) as f32)
    }
}
