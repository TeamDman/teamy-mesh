use super::super::super::cuda_pass::CudaPass;
use super::super::clean_mesh::CleanMesh;
use super::super::patch_boxes::patches;
use super::GPU;
use super::tree::Tree;
use eyre::Result;
use eyre::ensure;
use tch::Device;
use tch::Kind;
use tch::Tensor;
use teamy_cancellation::CancellationScope;

pub(super) const PAIRS: i64 = 4_194_304;
pub(super) struct Samples {
    pub normals: Tensor,
    pub faces: Vec<Tensor>,
    pub weights: Vec<Tensor>,
    pub counts: Vec<i64>,
}

/// Match the reference's largest-remainder allocation on the device.
fn allocate(areas: &Tensor) -> Result<Vec<i64>> {
    let n = areas.size1()?;
    ensure!((1..=16384).contains(&n), "Too many oriented patches");
    let minimum = 256;
    let free = PAIRS - minimum * n;
    let total = areas.f_sum(Kind::Float)?;
    let normalized = if total.f_double_value(&[])? <= 0. {
        areas.f_ones_like()?.f_div_scalar(n)?
    } else {
        areas.f_div(&total)?
    };
    let ideal = normalized.f_mul_scalar(free)?;
    let whole = ideal.f_floor()?;
    let counts = whole.f_to_kind(Kind::Int64)?.f_add_scalar(minimum)?;
    let extra = PAIRS - counts.f_sum(Kind::Int64)?.f_int64_value(&[])?;
    ensure!((0..=n).contains(&extra), "Inconsistent ray budget");
    let mut result = Vec::<i64>::try_from(&counts.f_to_device(Device::Cpu)?)?;
    if extra > 0 {
        let (_, ids) = ideal.f_sub(&whole)?.f_topk(extra, 0, true, false)?;
        for i in Vec::<i64>::try_from(&ids.f_to_device(Device::Cpu)?)? {
            result[usize::try_from(i)?] += 1;
        }
    }
    ensure!(result.iter().sum::<i64>() == PAIRS, "Partial ray budget");
    Ok(result)
}

// The upstream disjoint-set joins by largest face index. Sort that label
// on the device, which also preserves its ordering of tied face indices.
fn groups(mesh: &CleanMesh, cancel: &CancellationScope) -> Result<Vec<Tensor>> {
    let ids = patches(mesh, cancel)?;
    let mut high = vec![0_i32; ids.len()];
    let mut sizes = vec![0_i64; ids.len()];
    for (i, &id) in ids.iter().enumerate() {
        if i.is_multiple_of(8192) {
            cancel.bail_if_cancelled()?;
        }
        high[id] = i32::try_from(i)?;
    }
    let mut labels = Vec::with_capacity(ids.len());
    for (i, id) in ids.into_iter().enumerate() {
        if i.is_multiple_of(8192) {
            cancel.bail_if_cancelled()?;
        }
        labels.push(high[id]);
        sizes[usize::try_from(high[id])?] += 1;
    }
    sizes.retain(|&count| count != 0);
    ensure!(
        (1..=16384).contains(&sizes.len()),
        "Too many patches to preserve the minimum ray budget"
    );
    let ordered = Tensor::f_from_slice(&labels)?
        .f_to_device(GPU)?
        .f_argsort(0, false)?;
    Ok(ordered.f_split_with_sizes(sizes.as_slice(), 0)?)
}

impl Samples {
    pub(super) fn prepare(
        mesh: &CleanMesh,
        tree: &Tree,
        pass: &CudaPass,
        cancel: &CancellationScope,
    ) -> Result<Self> {
        let faces = groups(mesh, cancel)?;
        pass.monitor(cancel)?;
        let origin = tree.faces.f_select(1, 0)?;
        let u = tree.faces.f_select(1, 1)?.f_sub(&origin)?;
        let v = tree.faces.f_select(1, 2)?.f_sub(&origin)?;
        let normal = u.f_linalg_cross(&v, 1)?;
        let lengths = normal.f_norm_scalaropt_dim(2., [1], false)?;
        let areas = lengths.f_mul_scalar(0.5)?;
        let normals = normal.f_div(&lengths.f_clamp_min(1e-15)?.f_unsqueeze(1)?)?;
        let mut weights = Vec::with_capacity(faces.len());
        let mut totals = Vec::with_capacity(faces.len());
        for idx in &faces {
            pass.monitor(cancel)?;
            let local = areas.f_index_select(0, idx)?;
            let sum = local.f_sum(Kind::Float)?;
            let value = sum.f_double_value(&[])?;
            ensure!(value.is_finite(), "Invalid component surface area");
            totals.push(sum);
            weights.push(if value > 0. {
                local
            } else {
                local.f_ones_like()?
            });
        }
        let counts = allocate(&Tensor::f_stack(&totals, 0)?)?;
        Ok(Self {
            normals,
            faces,
            weights,
            counts,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn split_largest_remainder_budget_across_all_regions() -> Result<()> {
        assert_eq!(allocate(&Tensor::f_from_slice(&[1_f32])?)?, [PAIRS]);
        let counts = allocate(&Tensor::f_from_slice(&[1_f32, 2., 0.])?)?;
        assert_eq!(counts[2], 256);
        assert_eq!(counts[0] + counts[1] + counts[2], PAIRS);
        assert!(((counts[0] - 256) * 2 - (counts[1] - 256)).abs() <= 1);
        let flat = allocate(&Tensor::f_zeros([7], (Kind::Float, Device::Cpu))?)?;
        assert_eq!(flat.iter().sum::<i64>(), PAIRS);
        Ok(())
    }
}
