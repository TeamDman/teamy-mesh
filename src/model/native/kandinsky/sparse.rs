use super::decoder::Decoder;
use super::order::permutation;
use super::rotation::Rotation;
use super::trace::Trace;
use crate::model::kandinsky::Flow;
use crate::sdk::EtaBasis;
use crate::sdk::Progress;
use eyre::Result;
use eyre::ensure;
use std::time::Instant;
use tch::Device;
use tch::Kind;
use tch::Tensor;
use teamy_cancellation::CancellationScope;

// Gather just the 128 query rows and their local halo. In particular the
// detail path must never allocate an N by N attention score matrix.
impl Decoder<'_> {
    fn sliding(
        &self,
        q: &Tensor,
        k: &Tensor,
        v: &Tensor,
        cancel: &CancellationScope,
    ) -> Result<Tensor> {
        let window: i64 = match self.stage {
            Flow::Coarse => 2048,
            Flow::Detail => 8192,
        };
        let n = q.size3()?.0;
        let ids = Tensor::f_arange(n, (Kind::Int64, Device::Cuda(0)))?;
        let mut result = Vec::new();
        for start in (0..n).step_by(128) {
            if start % 2048 == 0 {
                self.pass.monitor(cancel)?;
            }
            cancel.bail_if_cancelled()?;
            let end = (start + 128).min(n);
            let first = (start - window).max(0);
            let last = (end + window).min(n);
            let count = end - start;
            let keys = last - first;
            let mask = ids
                .f_narrow(0, first, keys)?
                .f_sub(&ids.f_narrow(0, start, count)?.f_unsqueeze(1)?)?
                .f_abs()?
                .f_le(window)?;
            let out = Self::attend(
                &q.f_narrow(0, start, count)?,
                &k.f_narrow(0, first, keys)?,
                &v.f_narrow(0, first, keys)?,
                Some(&mask),
            )?;
            result.push(out);
        }
        Ok(Tensor::f_cat(&result, 0)?)
    }

    fn sparse_attention(
        &self,
        x: &Tensor,
        root: &str,
        rotation: &Rotation,
        order: &(Tensor, Tensor),
        cancel: &CancellationScope,
    ) -> Result<Tensor> {
        let hidden = self.norm(x, &format!("{root}.norm"), false)?;
        let qkv = self.linear(&hidden, &format!("{root}.to_qkv"), false)?;
        drop(hidden);
        let project = |base, slot: &str| -> Result<Tensor> {
            let value = self.head(
                &qkv.f_narrow(1, base, 768)?,
                &format!("{root}.qk_norm.{slot}"),
            )?;
            Ok(rotation
                .apply(&self.kernel, &value)?
                .f_index_select(0, &order.0)?)
        };
        let query = project(0, "qscale")?;
        let key = project(768, "kscale")?;
        let value = qkv
            .f_narrow(1, 1536, 768)?
            .f_index_select(0, &order.0)?
            .f_view([-1, 16, 48])?;
        drop(qkv);
        let result = self
            .sliding(&query, &key, &value, cancel)?
            .f_index_select(0, &order.1)?;
        self.linear(&result, &format!("{root}.to_out"), false)
    }

    pub(super) fn residual_mlp(
        &self,
        x: &Tensor,
        root: &str,
        scale: &str,
        cancel: &CancellationScope,
    ) -> Result<Tensor> {
        let mut chunks = Vec::new();
        let rows = x.size2()?.0;
        for start in (0..rows).step_by(262_144) {
            self.pass.monitor(cancel)?;
            let input = x.f_narrow(0, start, (rows - start).min(262_144))?;
            let normalized = self.norm(&input, &format!("{root}.ffn.norm"), false)?;
            let ffn = self.ffn(&normalized, &format!("{root}.ffn."))?;
            chunks.push(input.f_add(&self.norm(&ffn, &format!("{root}.{scale}"), true)?)?);
        }
        Ok(Tensor::f_cat(&chunks, 0)?)
    }
    pub(super) fn sparse(
        &self,
        logits: &Tensor,
        features: &Tensor,
        trace: &mut Trace<'_>,
        notify: &mut impl FnMut(&Progress),
        cancel: &CancellationScope,
    ) -> Result<(Tensor, Tensor, Tensor)> {
        let res = self.resolution();
        let part = if self.stage == Flow::Coarse {
            "anchors"
        } else {
            "decode"
        };
        self.pass.before("Kandinsky3D sparse decoder", cancel)?;
        let active = logits
            .f_gt(0.)?
            .f_view([res, res, res])?
            .f_nonzero()?
            .f_contiguous()?;
        let n = active.size2()?.0;
        ensure!(
            (4..=262_144).contains(&n),
            "Too many occupied cells for native attention. Refusing to truncate {n} cells"
        );
        let mut xyz = vec![0_i64; active.numel()];
        let count = xyz.len();
        active
            .f_to_device(Device::Cpu)?
            .f_copy_data(&mut xyz, count)?;
        let mut coords = Vec::with_capacity(usize::try_from(n)?);
        for [x, y, z] in xyz.as_chunks::<3>().0 {
            coords.push([u16::try_from(*x)?, u16::try_from(*y)?, u16::try_from(*z)?]);
        }
        let indices = |v: &[i64]| Tensor::f_from_slice(v)?.f_to_device(Device::Cuda(0));
        let mut orders = Vec::new();
        for index in 0..4 {
            let (fwd, bwd) = permutation(&coords, index, cancel)?;
            orders.push((indices(&fwd)?, indices(&bwd)?));
        }
        let points = active
            .f_to_kind(Kind::Float)?
            .f_add_scalar(0.5)?
            .f_div_scalar(res)?
            .f_mul_scalar(2.)?
            .f_sub_scalar(1.)?;
        let rotary = Rotation::voxel(&points, self.stage)?;
        let mut state = self.linear(&Self::features(&points)?, "upsampler.sparse_pos", true)?;
        trace.sample(part, "sparse_pos", &state, cancel)?;
        let mut progress = Progress {
            phase: format!("Kandinsky3D {} sparse blocks", self.stage.name()),
            items_total: Some(8),
            eta_basis: EtaBasis::Items,
            ..Progress::default()
        };
        let started = Instant::now();
        notify(&progress);
        for index in 0..8 {
            self.pass.monitor(cancel)?;
            if index % 4 == 0 {
                let cross = format!("upsampler.sparse_decoders.{}", index / 4);
                let kv = self.context(&cross, features)?;
                let mut output = Vec::new();
                for start in (0..n).step_by(262_144) {
                    self.pass.monitor(cancel)?;
                    let input = state.f_narrow(0, start, (n - start).min(262_144))?;
                    output.push(self.cross(&cross, &input, &kv)?);
                }
                state = Tensor::f_cat(&output, 0)?;
            }
            if index == 0 {
                trace.sample(part, "sparse_cross", &state, cancel)?;
            }
            let root = format!("upsampler.sparse_blocks.{index}");
            let a = self.sparse_attention(
                &state,
                &format!("{root}.attn"),
                &rotary,
                &orders[index % 4],
                cancel,
            )?;
            if index == 0 {
                trace.sample(part, "sparse_attn", &a, cancel)?;
            }
            let x = state.f_add(&self.norm(&a, &format!("{root}.attn_resnorm"), true)?)?;
            state = self.residual_mlp(&x, &root, "ffn_resnorm", cancel)?;
            self.pass.block(cancel)?;
            trace.sample(part, &format!("sparse_{index}"), &state, cancel)?;
            progress.items_done += 1;
            progress.measure(started.elapsed());
            notify(&progress);
        }
        let base = self.linear(&state, "upsampler.ups.0", false)?;
        trace.sample(part, "up_0", &base, cancel)?;
        let values = self.prune(&base, 0, cancel)?;
        trace.sample(part, "prune_0", &values, cancel)?;
        Ok((active, base, values))
    }

    pub(super) fn prune(
        &self,
        input: &Tensor,
        level: u8,
        cancel: &CancellationScope,
    ) -> Result<Tensor> {
        let root = format!("upsampler.prunes.{level}");
        let x = self.residual_mlp(input, &root, "resffn", cancel)?;
        let values = self.linear(
            &self.centered(&x, &format!("{root}.out_norm"))?,
            &format!("{root}.out_map"),
            true,
        )?;
        Ok(values
            .f_to_kind(Kind::Float)?
            .f_div_scalar(50.)?
            .f_tanh()?
            .f_mul_scalar(50.)?)
    }
}
