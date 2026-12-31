use super::GPU;
use super::tree::Tree;
use eyre::Result;
use tch::Device;
use tch::Kind;
use tch::Tensor;

pub(super) struct Rays {
    pub origins: Tensor,
    pub directions: Tensor,
    pub ignored: Tensor,
}
const OPTIONS: (Kind, Device) = (Kind::Float, GPU);
impl Rays {
    pub(super) fn sample(
        tree: &Tree,
        normals: &Tensor,
        component: &Tensor,
        weights: &Tensor,
        count: i64,
    ) -> Result<Self> {
        let selected = weights.f_multinomial(count, true)?;
        let faces = component.f_index_select(0, &selected)?;
        let tri = tree.faces.f_index_select(0, &faces)?;
        let uv = Tensor::f_rand([count, 2], OPTIONS)?;
        let u = uv.f_narrow(1, 0, 1)?.f_sqrt()?;
        let v = uv.f_narrow(1, 1, 1)?;
        let first = u.f_rsub_scalar(1.)?.f_mul(&tri.f_select(1, 0)?)?;
        let second = u
            .f_mul(&v.f_rsub_scalar(1.)?)?
            .f_mul(&tri.f_select(1, 1)?)?;
        let third = u.f_mul(&v)?.f_mul(&tri.f_select(1, 2)?)?;
        let points = first.f_add(&second)?.f_add(&third)?;
        let normal = normals.f_index_select(0, &faces)?;
        let random = Tensor::f_randn([count, 3], OPTIONS)?;
        let dirs = random.f_div(
            &random
                .f_norm_scalaropt_dim(2., [1], true)?
                .f_clamp_min(1e-15)?,
        )?;
        let reverse = dirs
            .f_mul(&normal)?
            .f_sum_dim_intlist(&[1_i64][..], true, Kind::Float)?
            .f_lt(0.)?;
        let outward = dirs.f_neg()?.f_where_self(&reverse, &dirs)?;
        let offset = normal.f_mul_scalar(tree.distance)?;
        Ok(Self {
            origins: Tensor::f_cat(&[points.f_add(&offset)?, points.f_sub(&offset)?], 0)?,
            directions: Tensor::f_cat(&[&outward, &outward.f_neg()?], 0)?,
            ignored: Tensor::f_cat(&[&faces, &faces], 0)?,
        })
    }
}
