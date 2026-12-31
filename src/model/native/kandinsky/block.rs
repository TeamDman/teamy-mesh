use super::super::warp::Warp;
use super::parameters::Parameters;
use super::rotation::Rotation;
use super::trace::Trace;
use eyre::Result;
use eyre::ensure;
use tch::Kind;
use tch::Tensor;
use teamy_cancellation::CancellationScope;

/// One coupled geometry/image block. Both self and cross normalizations
/// have their own softmax. Cross queries and keys are not rotated.
pub(super) struct Block<'a> {
    pub(super) net: &'a Parameters,
    pub(super) kernel: &'a Warp,
    pub(super) object: &'a Rotation,
    pub(super) image: &'a Rotation,
    pub(super) stage: &'a str,
    pub(super) index: u8,
    pub(super) width: i64,
}
impl Block<'_> {
    fn root(&self, key: &str) -> String {
        format!("dit.flow.blocks.{}.{key}", self.index)
    }
    fn linear(
        &self,
        input: &Tensor,
        key: &str,
        bias: bool,
        trace: &mut Option<&mut Trace<'_>>,
        cancel: &CancellationScope,
    ) -> Result<Tensor> {
        let value = self.net.linear(input, &self.root(key), bias, Kind::Half)?;
        if self.index == 0
            && let Some(log) = trace
        {
            log.sample(self.stage, &format!("first_{key}"), &value, cancel)?;
        }
        Ok(value)
    }
    fn modulate(&self, input: &Tensor, mods: &Tensor) -> Result<Tensor> {
        let shift = mods.f_narrow(-1, 0, self.width)?;
        let scale = mods
            .f_narrow(-1, self.width, self.width)?
            .f_add_scalar(1.)?;
        Ok(self.kernel.rms(input)?.f_mul(&scale)?.f_add(&shift)?)
    }
    fn residual(&self, x: &Tensor, delta: &Tensor, mods: &Tensor) -> Result<Tensor> {
        let gate = mods.f_narrow(-1, 2 * self.width, self.width)?.f_tanh()?;
        Ok(x.f_add(&gate.f_mul(&self.kernel.rms(delta)?)?)?)
    }
    fn head(&self, view: &Tensor, scale: &str, rotate: Option<&Rotation>) -> Result<Tensor> {
        let width = view.size2()?.1 / 12;
        let by_head = view.f_view([-1, 12, width])?;
        let temperature = (25. / f64::from(i32::try_from(width)?).sqrt()).sqrt();
        let factor = self.net.get(&self.root(scale))?.f_add_scalar(temperature)?;
        let unit = self.kernel.rms(&by_head)?.f_mul(&factor)?;
        if let Some(phases) = rotate {
            phases.apply(self.kernel, &unit)
        } else {
            Ok(unit)
        }
    }
    fn attention(query: &Tensor, key: &Tensor, value: &Tensor) -> Result<Tensor> {
        let pack = |x: &Tensor| {
            x.f_view([-1, 12, query.size3()?.2])?
                .f_transpose(0, 1)?
                .f_unsqueeze(0)
        };
        let q = pack(query)?;
        let k = pack(key)?;
        let v = pack(value)?;
        // The dense 32K attention matrix is never materialized. Enforce
        // fused dispatch before a call can reach the much larger math path.
        let backend = Tensor::f_internal_fused_sdp_choice::<&Tensor>(
            &q, &k, &v, None, 0., false, None, false,
        )?;
        ensure!(
            matches!(backend, 1..=3),
            "No memory-bounded SDPA backend for this geometry head"
        );
        Ok(Tensor::f_scaled_dot_product_attention::<&Tensor>(
            &q, &k, &v, None, 0., false, None, false,
        )?
        .f_select(0, 0)?
        .f_transpose(0, 1)?
        .f_reshape([query.size3()?.0, -1])?)
    }
    fn object_channels(
        &self,
        op: &Tensor,
        ip: &Tensor,
        shared: bool,
        cancel: &CancellationScope,
    ) -> Result<Tensor> {
        let width = self.width;
        let image = 2 * width / 3;
        let query = self.head(&op.f_narrow(-1, 0, width)?, "qscale", Some(self.object))?;
        let key = self.head(&op.f_narrow(-1, width, width)?, "kscale", Some(self.object))?;
        let own = Self::attention(&query, &key, &op.f_narrow(-1, 2 * width, width)?)?;
        drop((query, key));
        cancel.bail_if_cancelled()?;
        let offset = if shared { 0 } else { 4 * image };
        let query = self.head(&op.f_narrow(-1, 3 * width, width)?, "cross_qscale", None)?;
        let key = self.head(&ip.f_narrow(-1, offset, width)?, "cross_kscale", None)?;
        let cross = Self::attention(&query, &key, &ip.f_narrow(-1, offset + width, width)?)?;
        drop((query, key));
        let offset = 4 * width + if shared { 0 } else { 2 * image };
        let ff = 4 * width;
        // Keep the single output GEMM shape. Only the independent
        // elementwise gate is tiled, directly into the final layout.
        let rows = op.size2()?.0;
        let packed = Tensor::f_empty([rows, 2 * width + ff], (op.kind(), op.device()))?;
        packed.f_narrow(1, 0, width)?.f_copy_(&own)?;
        packed.f_narrow(1, width, width)?.f_copy_(&cross)?;
        drop((own, cross));
        let mut begin = 0;
        while begin < rows {
            cancel.bail_if_cancelled()?;
            let count = (rows - begin).min(2048);
            let part = op.f_narrow(0, begin, count)?;
            let gated = self.kernel.swiglu(
                &part.f_narrow(-1, offset, ff)?,
                &part.f_narrow(-1, offset + ff, ff)?,
            )?;
            packed
                .f_narrow(0, begin, count)?
                .f_narrow(1, 2 * width, ff)?
                .f_copy_(&gated)?;
            begin += count;
        }
        Ok(packed)
    }
    fn image_channels(
        &self,
        op: &Tensor,
        ip: &Tensor,
        cancel: &CancellationScope,
    ) -> Result<Tensor> {
        let width = self.width;
        let image = 2 * width / 3;
        let query = self.head(&ip.f_narrow(-1, 0, image)?, "qscale_cond", Some(self.image))?;
        let key = self.head(
            &ip.f_narrow(-1, image, image)?,
            "kscale_cond",
            Some(self.image),
        )?;
        let own = Self::attention(&query, &key, &ip.f_narrow(-1, 2 * image, image)?)?;
        drop((query, key));
        cancel.bail_if_cancelled()?;
        let query = self.head(
            &ip.f_narrow(-1, 3 * image, image)?,
            "cond_cross_qscale",
            None,
        )?;
        let key = self.head(
            &op.f_narrow(-1, 4 * width, image)?,
            "cond_cross_kscale",
            None,
        )?;
        let cross = Self::attention(&query, &key, &op.f_narrow(-1, 4 * width + image, image)?)?;
        drop((query, key));
        let offset = 4 * image + 2 * width;
        let ff = 6 * image;
        let hidden = self.kernel.swiglu(
            &ip.f_narrow(-1, offset, ff)?,
            &ip.f_narrow(-1, offset + ff, ff)?,
        )?;
        Ok(Tensor::f_cat(&[own, cross, hidden], -1)?)
    }
    pub(super) fn forward(
        &self,
        obj: &Tensor,
        cond: &Tensor,
        time: &Tensor,
        trace: &mut Option<&mut Trace<'_>>,
        cancel: &CancellationScope,
    ) -> Result<(Tensor, Tensor)> {
        cancel.bail_if_cancelled()?;
        let shared = self.index >= 24;
        let object_mod = self.linear(time, "obj_mod", true, trace, cancel)?;
        let image_mod = self.linear(time, "cond_mod", true, trace, cancel)?;
        let objects = self.linear(
            &self.modulate(obj, &object_mod)?,
            "obj_in",
            false,
            trace,
            cancel,
        )?;
        let images = self.linear(
            &self.modulate(cond, &image_mod)?,
            "cond_in",
            false,
            trace,
            cancel,
        )?;
        let channels = self.object_channels(&objects, &images, shared, cancel)?;
        let delta = self.linear(&channels, "out", false, trace, cancel)?;
        drop(channels);
        let updated = self.residual(obj, &delta, &object_mod)?;
        drop(delta);
        let image = if shared {
            cond.shallow_clone()
        } else {
            let channels = self.image_channels(&objects, &images, cancel)?;
            let delta = self.linear(&channels, "cond_out", false, trace, cancel)?;
            self.residual(cond, &delta, &image_mod)?
        };
        if matches!(self.index, 0 | 1 | 23 | 24 | 47)
            && let Some(log) = trace
        {
            log.sample(
                self.stage,
                &format!("block{}_object", self.index),
                &updated,
                cancel,
            )?;
            log.sample(
                self.stage,
                &format!("block{}_condition", self.index),
                &image,
                cancel,
            )?;
        }
        Ok((updated, image))
    }
}
