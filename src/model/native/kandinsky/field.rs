use super::TensorInfo;
use super::coarse_tree::CoarseTree;
use super::decoder::Decoder;
use super::lattice::Lattice;
use super::trace::Trace;
use crate::model::kandinsky::Flow;
use crate::sdk::EtaBasis;
use crate::sdk::Progress;
use eyre::Result;
use eyre::ensure;
use sha2::Digest;
use sha2::Sha256;
use std::time::Instant;
use tch::Device;
use tch::Kind;
use tch::Tensor;
use teamy_cancellation::CancellationScope;

const MODEL: (Kind, Device) = (Kind::Half, Device::Cuda(0));
const CHUNK: usize = 262_144;

pub(super) struct Field {
    pub(super) lattice: Lattice,
    pub(super) sdf: Tensor,
    pub(super) digest: String,
}

impl Field {
    pub(super) fn digest(values: &Tensor, cancel: &CancellationScope) -> Result<String> {
        let flat = values.f_contiguous()?.f_view([-1])?;
        let n = flat.size1()?;
        ensure!(
            matches!(flat.kind(), Kind::Float | Kind::Int),
            "Unsupported field digest"
        );
        let mut sum = Sha256::new();
        let mut bytes = vec![0_u8; 4 * CHUNK];
        for start in (0..n).step_by(CHUNK) {
            cancel.bail_if_cancelled()?;
            let count = (n - start).min(i64::try_from(CHUNK)?);
            let part = flat.f_narrow(0, start, count)?.f_to_device(Device::Cpu)?;
            part.f_copy_data_u8(&mut bytes, part.numel())?;
            sum.update(&bytes[..4 * part.numel()]);
        }
        Ok(format!("{:x}", sum.finalize()))
    }
    // Ordinals cease to identify corresponding points once any occupancy
    // threshold differs. Compare the values actually evaluated at the
    // oracle's XYZ keys. Never re-run the decoder at missing positions.
    fn sample_ids(
        &self,
        trace: &Trace<'_>,
        part: &str,
        cancel: &CancellationScope,
    ) -> Result<Tensor> {
        let n = self.sdf.size1()?;
        let count = n.min(4096);
        let Some(dir) = trace.reference() else {
            return Ok(Tensor::f_arange(count, (Kind::Int64, Device::Cuda(0)))?
                .f_mul_scalar(n)?
                .f_floor_divide_scalar(count)?);
        };
        let (_, world) = TensorInfo::read(
            dir,
            &format!("{part}_queries"),
            &[count, 3],
            4096 * 3,
            cancel,
        )?;
        let r = self.lattice.resolution();
        let xyz = world.f_add_scalar(1.)?.f_mul_scalar(r / 2)?;
        ensure!(
            xyz.f_min()?.f_double_value(&[])? >= 0.
                && xyz.f_max()?.f_double_value(&[])? <= f64::from(i32::try_from(r)?)
                && xyz.f_equal(&xyz.f_round()?)?,
            "Expected reference queries on the evaluation lattice"
        );
        let xyz = xyz.f_to_kind(Kind::Int64)?;
        let codes = xyz
            .f_select(1, 0)?
            .f_mul_scalar(r + 1)?
            .f_add(&xyz.f_select(1, 1)?)?
            .f_mul_scalar(r + 1)?
            .f_add(&xyz.f_select(1, 2)?)?
            .f_to_device(Device::Cuda(0))?;
        let input = &self.lattice.codes;
        let ids = codes
            .f_searchsorted(input, false, false, "left", None::<&Tensor>)?
            .f_clamp_max(n - 1)?;
        let missing = codes
            .f_ne_tensor(&input.f_index_select(0, &ids)?)?
            .f_count_nonzero(None)?
            .f_int64_value(&[])?;
        ensure!(
            missing == 0,
            "No native value at {missing} of {count} reference lattice points"
        );
        Ok(ids)
    }

    fn observe(&self, trace: &mut Trace<'_>, part: &str, cancel: &CancellationScope) -> Result<()> {
        if !trace.tracing() {
            return Ok(());
        }
        let ids = self.sample_ids(trace, part, cancel)?;
        let codes = self.lattice.codes.f_index_select(0, &ids)?;
        let extent = self.lattice.resolution() + 1;
        let x = codes.f_floor_divide_scalar(extent * extent)?;
        let y = codes.f_floor_divide_scalar(extent)?.f_remainder(extent)?;
        let z = codes.f_remainder(extent)?;
        let world = Tensor::f_stack(&[x, y, z], 1)?
            .f_to_kind(Kind::Float)?
            .f_mul_scalar(2.)?
            .f_div_scalar(extent - 1)?
            .f_sub_scalar(1.)?;
        trace.record(&format!("{part}_queries"), &world, false, cancel)?;
        trace.record(
            &format!("{part}_field_samples"),
            &self.sdf.f_index_select(0, &ids)?,
            false,
            cancel,
        )
    }
}

fn stencil() -> Result<Tensor> {
    let mut all = Vec::with_capacity(8 * 96 * 4);
    for parity in 0_i32..8 {
        let mut offsets = Vec::new();
        for x in -3_i8..=3 {
            for y in -3_i8..=3 {
                for z in -3_i8..=3 {
                    let d =
                        |t: i8, axis: u32| (2 * i32::from(t) + 1 - ((parity >> axis) & 1)).pow(2);
                    let distance = d(x, 2) + d(y, 1) + d(z, 0);
                    if distance < 27 {
                        offsets.push((distance, [x, y, z, 1]));
                    }
                }
            }
        }
        ensure!(offsets.len() <= 96, "Invalid attention support");
        offsets.sort_unstable();
        for i in 0..96 {
            all.extend_from_slice(&offsets.get(i).map_or([0; 4], |row| row.1));
        }
    }
    Ok(Tensor::f_from_slice(&all)?.f_to_device(Device::Cuda(0))?)
}

fn axes() -> Result<Tensor> {
    let opt = (Kind::Double, Device::Cuda(0));
    let t = Tensor::f_arange(2049, opt)?
        .f_div_scalar(1024.)?
        .f_sub_scalar(1.)?;
    let powers = Tensor::f_arange(11, opt)?.f_div_scalar(11.)?;
    let angle = t
        .f_unsqueeze(1)?
        .f_mul(&Tensor::f_pow_scalar(2048., &powers)?)?;
    Ok(Tensor::f_cat(&[angle.f_sin()?, angle.f_cos()?], 1)?
        .f_to_kind(Kind::Float)?
        .f_to_kind(Kind::Half)?)
}

impl Decoder<'_> {
    fn relative(&self, grid: &Lattice) -> Result<Tensor> {
        let w = self.net.get("vae.field.field_attn_weights")?;
        ensure!(
            w.kind() == Kind::Half && w.size() == [4, 3, 39, 24],
            "Unexpected field projection"
        );
        let result = Tensor::f_empty([1331, 288], MODEL)?;
        // SAFETY: 11 cubed offset rows, three groups of four 24-wide
        // heads and one contiguous projection for each position.
        unsafe {
            self.kernel
                .field_call(4, grid.descriptor(1331)?, &[w, &result])
        }?;
        Ok(result)
    }
    pub(super) fn key_values(&self, state: &Tensor, cancel: &CancellationScope) -> Result<Tensor> {
        let n = state.size2()?.0;
        if self.stage == Flow::Coarse && n <= 3_145_728 {
            let x = self.norm(state, "field.feat_norm", false)?;
            return self.linear(&x, "field.kv_map", false);
        }
        let projection = Tensor::f_empty([n, 192], MODEL)?;
        for start in (0..n).step_by(CHUNK) {
            self.pass.monitor(cancel)?;
            let count = (n - start).min(i64::try_from(CHUNK)?);
            let x = self.norm(&state.f_narrow(0, start, count)?, "field.feat_norm", false)?;
            let kv = self.linear(&x, "field.kv_map", false)?;
            projection.f_narrow(0, start, count)?.f_copy_(&kv)?;
        }
        Ok(projection)
    }
    fn query(
        &self,
        grid: &Lattice,
        codes: &Tensor,
        axes: &Tensor,
        kv: &Tensor,
        support: &[Tensor; 3],
        relative: &Tensor,
    ) -> Result<Tensor> {
        let n = codes.size1()?;
        let descriptor = grid.descriptor(n)?;
        ensure!(
            codes.kind() == Kind::Int64
                && (1..=3_145_728).contains(&n)
                && axes.size2()? == (2049, 22)
                && axes.kind() == Kind::Half,
            "Invalid position table"
        );
        let embedded = Tensor::f_empty([n, 69], MODEL)?;
        // SAFETY: each checked corner produces exactly 69 channels
        // from the complete 2049-entry coordinate table.
        unsafe {
            self.kernel
                .field_call(3, descriptor, &[codes, axes, &embedded])
        }?;
        let q = self.linear(&embedded, "field.qpos", true)?;
        drop(embedded);
        ensure!(
            q.kind() == Kind::Half
                && q.size2()? == (n, 96)
                && kv.kind() == Kind::Half
                && kv.size2()? == (descriptor[2], 192)
                && support[2].size1()? == 8 * 96 * 4
                && support[2].kind() == Kind::Int8
                && relative.size2()? == (1331, 288)
                && relative.kind() == Kind::Half,
            "Invalid field attention tensors"
        );
        let output = Tensor::f_empty([n, 96], MODEL)?;
        // SAFETY: at side 512 the private builder emits the depth-16
        // Morton tree with valid ranges and point permutations. Detail uses
        // the lattice rank table instead. All point IDs are device-checked.
        unsafe {
            self.kernel.field_call(
                5,
                descriptor,
                &[
                    codes,
                    &support[0],
                    &support[1],
                    &support[2],
                    &grid.point_keys,
                    &q,
                    kv,
                    relative,
                    &output,
                ],
            )
        }?;
        let mut q = q;
        let _ = q.f_add_(&self.linear(&output, "field.to_out", true)?)?;
        drop(output);
        let norm = self.norm(&q, "field.ffn.norm", false)?;
        let _ = q.f_add_(&self.ffn(&norm, "field.ffn.")?)?;
        drop(norm);
        let sdf = self.linear(&self.centered(&q, "field.out_norm")?, "field.out_map", true)?;
        Ok(sdf.f_view([-1])?.f_to_kind(Kind::Float)?)
    }
    pub(super) fn field(
        &self,
        input: (Lattice, Tensor),
        part: &str,
        trace: &mut Trace<'_>,
        notify: &mut impl FnMut(&Progress),
        cancel: &CancellationScope,
    ) -> Result<Field> {
        let (grid, kv) = input;
        self.pass
            .before("Kandinsky3D signed distance field", cancel)?;
        let axes = axes()?;
        let support = if grid.side == 512 {
            let tree = CoarseTree::build(&grid, cancel)?;
            ensure!(
                tree.bounds.size2()? == (131_071, 4)
                    && tree.order.size1()? == grid.point_keys.size1()?,
                "Invalid coarse BVH"
            );
            [tree.bounds, tree.order, stencil()?]
        } else {
            [
                grid.point_bits.shallow_clone(),
                grid.point_rank.shallow_clone(),
                stencil()?,
            ]
        };
        let relative = self.relative(&grid)?;
        let n = grid.codes.size1()?;
        let sdf = Tensor::f_empty([n], (Kind::Float, Device::Cuda(0)))?;
        let mut report = Progress {
            phase: format!("Kandinsky3D {}³ field", grid.resolution()),
            items_total: Some(u64::try_from(n)?),
            eta_basis: EtaBasis::Items,
            ..Progress::default()
        };
        let start = Instant::now();
        notify(&report);
        // Keep the coarse projection's training width and full row count when
        // it fits the measured budget. Tile larger workloads and the detail grid.
        let rows = if grid.side == 512 && n <= 3_145_728 {
            usize::try_from(n)?
        } else {
            CHUNK
        };
        for begin in (0..n).step_by(rows) {
            self.pass.monitor(cancel)?;
            let count = (n - begin).min(i64::try_from(rows)?);
            let codes = grid.codes.f_narrow(0, begin, count)?;
            let result = self.query(&grid, &codes, &axes, &kv, &support, &relative)?;
            sdf.f_narrow(0, begin, count)?.f_copy_(&result)?;
            self.pass.block(cancel)?;
            report.items_done = u64::try_from(begin + count)?;
            report.measure(start.elapsed());
            notify(&report);
        }
        drop(kv);
        ensure!(
            sdf.f_isfinite()?.f_all()?.f_int64_value(&[])? == 1,
            "Nonfinite implicit surface"
        );
        let digest = Field::digest(&sdf, cancel)?;
        let result = Field {
            lattice: grid,
            sdf,
            digest,
        };
        result.observe(trace, part, cancel)?;
        Ok(result)
    }
}
