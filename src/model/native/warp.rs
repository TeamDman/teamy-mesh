//! Optional RTX 4090 bfloat16 kernel. The guarded pipeline owns the GPU
//! lease until all tensor and module drops.
use super::query_pages::GUARD;
use super::query_pages::QueryPages;
use crate::model::StructureEvaluation;
use eyre::Result;
use eyre::ensure;
use eyre::eyre;
use std::ffi::c_void;
use std::ptr;
use std::ptr::NonNull;
use tch::Device;
use tch::Kind;
use tch::Tensor;
use teamy_cancellation::CancellationScope;

const IMAGE: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/mesh-attention-sm89.cubin"));
const OPTIONS: (Kind, Device) = (Kind::BFloat16, Device::Cuda(0));

unsafe extern "C" {
    fn mesh_warp_open(image: *const u8, output: *mut *mut c_void) -> i32;
    fn mesh_warp_close(owner: *mut c_void) -> i32;
    fn mesh_warp_run(
        owner: *mut c_void,
        query: *const c_void,
        key: *const c_void,
        value_t: *const c_void,
        key_tail: *const c_void,
        value_tail: *const c_void,
        output: *mut c_void,
        heads: i32,
        queries: i32,
        keys: i32,
        mode: i32,
        paired: i32,
        pages: i32,
        pitch_words: i32,
    ) -> i32;
}

/// One key/value segment with its logical row count. The positional split is a
/// multiple of the score tile so neither a key nor a reduction is duplicated.
struct Page {
    key: Tensor,
    value_t: Tensor,
    tokens: i64,
    paired: bool,
}

impl Page {
    fn shape(&self) -> Result<(i64, i64, i64, i64)> {
        let (batch, heads, stored, channels) = self.key.size4()?;
        let padded = (self.tokens + 31) / 32 * 32;
        let valid = if self.paired {
            batch == 1 && heads == 3 && stored == padded && self.value_t.size() == self.key.size()
        } else {
            stored == self.tokens && self.value_t.size4()? == (batch, heads, channels, padded)
        };
        ensure!(
            valid
                && channels == 128
                && (1..=8192).contains(&self.tokens)
                && self.key.is_contiguous()
                && self.value_t.is_contiguous(),
            "Mismatched packed page layout"
        );
        Ok((batch, heads, self.tokens, channels))
    }

    fn pack(key: &Tensor, value: &Tensor, paired: bool) -> Result<Self> {
        let (batch, heads, tokens, channels) = key.size4()?;
        ensure!(
            (1..=2).contains(&batch)
                && (1..=12).contains(&heads)
                && (1..=8192).contains(&tokens)
                && channels == 128
                && key.size() == value.size()
                && key.f_kind()? == OPTIONS.0
                && value.f_kind()? == OPTIONS.0
                && key.device() == value.device()
                && matches!(key.device(), Device::Cpu | Device::Cuda(0)),
            "Unexpected key page"
        );
        let key = key.f_to_device(OPTIONS.1)?.f_contiguous()?;
        let value = value.f_to_device(OPTIONS.1)?;
        let padding = (32 - tokens % 32) % 32;
        let padded = if padding == 0 {
            value
        } else {
            value.f_constant_pad_nd([0, 0, 0, padding])?
        };
        if paired {
            let full_key = if padding == 0 {
                key
            } else {
                key.f_constant_pad_nd([0, 0, 0, padding])?
            };
            let (key, value_t) = super::warp_layout::fragments(&full_key, &padded)?;
            return Ok(Self {
                key,
                value_t,
                tokens,
                paired,
            });
        }
        let value_t = padded.f_transpose(2, 3)?.f_contiguous()?;
        ensure!(
            value_t.size4()? == (batch, heads, 128, tokens + padding),
            "Mismatched value layout"
        );
        Ok(Self {
            key,
            value_t,
            tokens,
            paired,
        })
    }
}

pub(super) struct Warp {
    handle: Option<NonNull<c_void>>,
    paired: bool,
    batched: bool,
}

impl Warp {
    pub(super) fn open(cancel: &CancellationScope) -> Result<Self> {
        cancel.bail_if_cancelled()?;
        let mut pointer = ptr::null_mut();
        // SAFETY: The binary is compiled from local source for this target.
        // Its storage is static. Only success transfers one driver module.
        let code = unsafe { mesh_warp_open(IMAGE.as_ptr(), &raw mut pointer) };
        ensure!(
            code == 0,
            "Cannot load embedded sm_89 module (driver {code})"
        );
        let handle = NonNull::new(pointer).ok_or_else(|| eyre!("Missing attention module"))?;
        Ok(Self {
            handle: Some(handle),
            paired: false,
            batched: false,
        })
    }

    pub(super) fn for_stream(mut self, evaluation: Option<StructureEvaluation>) -> Self {
        self.batched = matches!(evaluation, Some(StructureEvaluation::WarpBatchedFma));
        self.paired =
            self.batched || matches!(evaluation, Some(StructureEvaluation::WarpPackedFma));
        self
    }

    pub(super) fn geometry_handle(&self) -> Result<NonNull<c_void>> {
        self.handle
            .ok_or_else(|| eyre!("Missing geometry kernel handle"))
    }

    fn release(&mut self) -> Result<()> {
        if let Some(handle) = self.handle.take() {
            // SAFETY: take transfers unique ownership. Every use of this
            // handle synchronizes the current device stream before returning.
            let code = unsafe { mesh_warp_close(handle.as_ptr()) };
            ensure!(code == 0, "Cannot release attention module (driver {code})");
        }
        Ok(())
    }

    pub(super) fn close(mut self) -> Result<()> {
        self.release()
    }

    pub(super) fn run(
        &self,
        [q, k, v]: [&Tensor; 3],
        mode: i32,
        cancel: &CancellationScope,
    ) -> Result<Tensor> {
        cancel.bail_if_cancelled()?;
        let (batch, heads, rows, width) = q.size4()?;
        let (other, keys, tokens, depth) = k.size4()?;
        ensure!(
            (1..=2).contains(&batch)
                && (1..=12).contains(&heads)
                && (1..=4096).contains(&rows)
                && width == 128
                && batch == other
                && heads == keys
                && depth == 128
                && (1..=4096).contains(&tokens)
                && k.size() == v.size()
                && (0..=63).contains(&mode),
            "Invalid warp attention shape or mode"
        );
        for operand in [q, k, v] {
            ensure!(
                (operand.f_kind()?, operand.device()) == OPTIONS,
                "The warp diagnostic requires CUDA bfloat16"
            );
        }
        // Pad queries only. Padded keys would change the softmax mass.
        let padding = (16 - rows % 16) % 16;
        let page = Page::pack(k, v, false)?;
        if padding == 0 {
            return self.launch(q, &page, None, mode, cancel);
        }
        let padded = q.f_constant_pad_nd([0, 0, 0, padding])?;
        Ok(self
            .launch(&padded, &page, None, mode, cancel)?
            .f_narrow(2, 0, rows)?)
    }

    fn launch(
        &self,
        q: &Tensor,
        first: &Page,
        tail: Option<&Page>,
        mode: i32,
        cancel: &CancellationScope,
    ) -> Result<Tensor> {
        cancel.bail_if_cancelled()?;
        let handle = self
            .handle
            .ok_or_else(|| eyre!("Attention module closed"))?;
        let (batch, heads, rows, width) = q.size4()?;
        let pages = QueryPages::check(rows, first.paired, self.batched)?;
        let (other, keys, span, depth) = first.shape()?;
        ensure!(
            (q.f_kind()?, q.device()) == OPTIONS
                && batch == other
                && heads == keys
                && width == depth
                && (0..=63).contains(&mode),
            "Invalid query page"
        );
        let (tokens, key_tail, value_tail) = if let Some(page) = tail {
            let extra = page.tokens;
            ensure!(
                span == 8192
                    && (1..=5277).contains(&extra)
                    && page.paired == first.paired
                    && page.shape()? == (batch, heads, extra, width),
                "Invalid second key page"
            );
            (span + extra, page.key.data_ptr(), page.value_t.data_ptr())
        } else {
            (span, ptr::null_mut(), ptr::null_mut())
        };
        ensure!(
            tokens <= 4096
                || (batch == 1
                    && heads <= 3
                    && tokens <= 13469
                    && pages.rows <= 1024
                    && mode == 21),
            "Invalid streamed attention dimensions"
        );
        ensure!(
            !first.paired || (batch == 1 && heads == 3 && pages.rows <= 1024 && mode == 21),
            "Unexpected paired launch geometry"
        );
        let query = q.f_contiguous()?;
        let count = batch * heads * pages.rows * width;
        let pitch = pages.pitch_words(batch * heads);
        let storage = Tensor::f_full([pages.count, 2 * pitch], -37., OPTIONS)?;
        let output = storage.f_narrow(1, GUARD, count)?;
        let pointers = [
            query.data_ptr(),
            first.key.data_ptr(),
            first.value_t.data_ptr(),
            output.data_ptr(),
            key_tail,
            value_tail,
        ];
        let used = if tail.is_some() { 6 } else { 4 };
        ensure!(
            pointers[..used]
                .iter()
                .all(|p| !p.is_null() && p.addr().is_multiple_of(if first.paired { 8 } else { 4 })),
            "Unaligned attention storage"
        );
        let groups = i32::try_from(batch * heads)?;
        let queries = i32::try_from(pages.rows)?;
        let page_count = i32::try_from(pages.count)?;
        let pitch_words = i32::try_from(pitch)?;
        let sequence = i32::try_from(tokens)?;
        cancel.bail_if_cancelled()?;
        // SAFETY: Pack checked contiguous device pages, channel count and
        // independent V padding. The optional page starts at the 8,192-row
        // tile boundary. Each warp writes 16 distinct rows. The driver call
        // waits on the current stream and retains no pointers. A paired
        // page has 32-row padding on both tensors and checked 8-byte
        // alignment. Only matching layouts reach the same launch. Each
        // z slice has its own payload, with a guard at each end. The
        // driver verifies the pitch in 32-bit words and the page count.
        let code = unsafe {
            mesh_warp_run(
                handle.as_ptr(),
                pointers[0],
                pointers[1],
                pointers[2],
                key_tail,
                value_tail,
                pointers[3],
                groups,
                queries,
                sequence,
                mode,
                i32::from(first.paired),
                page_count,
                pitch_words,
            )
        };
        ensure!(code == 0, "Warp attention failed (driver {code})");
        cancel.bail_if_cancelled()?;
        Self::unpack(&storage, pages, [batch, heads, rows, width])
    }

    fn unpack(storage: &Tensor, pages: QueryPages, shape: [i64; 4]) -> Result<Tensor> {
        let [batch, heads, _, width] = shape;
        let count = batch * heads * pages.rows * width;
        let sentinel = Tensor::f_full([pages.count, GUARD], -37., OPTIONS)?;
        ensure!(
            storage.f_narrow(1, 0, GUARD)?.f_equal(&sentinel)?
                && storage
                    .f_narrow(1, count + GUARD, GUARD)?
                    .f_equal(&sentinel)?,
            "Attention guard damaged"
        );
        Ok(storage
            .f_narrow(1, GUARD, count)?
            .f_view([pages.count, batch * heads, pages.rows, width])?
            .f_transpose(0, 1)?
            .f_reshape(shape)?)
    }

    /// Long keys stay in two independently packed segments. Only three
    /// heads and at most 1,024 queries belong to a logical page.
    pub(super) fn stream(
        &self,
        [q, k, v]: [&Tensor; 3],
        cancel: &CancellationScope,
    ) -> Result<Tensor> {
        cancel.bail_if_cancelled()?;
        let (batch, heads, rows, width) = q.size4()?;
        let tokens = k.size4()?.2;
        ensure!(
            batch == 1
                && matches!(heads, 3 | 12)
                && (1..=13469).contains(&rows)
                && width == 128
                && (1..=13469).contains(&tokens)
                && k.size4()? == (batch, heads, tokens, width)
                && k.size() == v.size()
                && q.f_kind()? == OPTIONS.0
                && q.device() == k.device()
                && q.device() == v.device()
                && (q.device() == Device::Cpu
                    || (q.device() == OPTIONS.1 && rows <= 8192 && tokens == 4101)),
            "Invalid streamed attention operands"
        );
        let joined = Tensor::f_empty([batch, heads, rows, width], (OPTIONS.0, q.device()))?;
        for h in (0..heads).step_by(3) {
            cancel.bail_if_cancelled()?;
            let page = |at: i64, length: i64| {
                let strip = |tensor: &Tensor| tensor.f_narrow(1, h, 3)?.f_narrow(2, at, length);
                Page::pack(&strip(k)?, &strip(v)?, self.paired)
            };
            let first = page(0, tokens.min(8192))?;
            let tail = (tokens > 8192)
                .then(|| page(8192, tokens - 8192))
                .transpose()?;
            self.query_tiles(
                &q.f_narrow(1, h, 3)?,
                &first,
                tail.as_ref(),
                &joined.f_narrow(1, h, 3)?,
                cancel,
            )?;
        }
        Ok(joined)
    }

    fn query_tiles(
        &self,
        q: &Tensor,
        first: &Page,
        tail: Option<&Page>,
        joined: &Tensor,
        cancel: &CancellationScope,
    ) -> Result<()> {
        let rows = q.size4()?.2;
        let mut at = 0;
        while at < rows {
            cancel.bail_if_cancelled()?;
            let count = QueryPages::next(rows - at, self.batched && first.paired);
            let pad = (16 - count % 16) % 16;
            let query = q.f_narrow(2, at, count)?.f_to_device(OPTIONS.1)?;
            let query = if pad == 0 {
                query
            } else {
                query.f_constant_pad_nd([0, 0, 0, pad])?
            };
            let result = self.launch(&query, first, tail, 21, cancel)?;
            joined
                .f_narrow(2, at, count)?
                .f_copy_(&result.f_narrow(2, 0, count)?)?;
            at += count;
        }
        Ok(())
    }

    /// Retain projected pages just through self-attention. There is no
    /// combined device allocation for all 13,469 rows. The batched
    /// kernel may dispatch eight independent query pages together.
    pub(super) fn cached_pages(
        &self,
        [q, k, v]: [&[Tensor]; 3],
        cancel: &CancellationScope,
    ) -> Result<Vec<Tensor>> {
        cancel.bail_if_cancelled()?;
        ensure!(
            (1..=2).contains(&q.len()) && k.len() == q.len() && v.len() == q.len(),
            "Expected one or two aligned QKV pages"
        );
        let heads = q[0].size4()?.1;
        let mut outputs = Vec::with_capacity(q.len());
        for (i, query) in q.iter().enumerate() {
            let rows = query.size4()?.2;
            ensure!(
                matches!(heads, 3 | 12)
                    && matches!(
                        (i, q.len(), rows),
                        (0, 1, 1..=8192) | (0, 2, 8192) | (1, 2, 1..=5277)
                    ),
                "Unexpected attention page boundary"
            );
            for tensor in [query, &k[i], &v[i]] {
                ensure!(
                    tensor.size4()? == (1, heads, rows, 128)
                        && (tensor.f_kind()?, tensor.device()) == OPTIONS,
                    "Invalid resident QKV page"
                );
            }
            outputs.push(Tensor::f_empty([1, heads, rows, 128], OPTIONS)?);
        }
        for h in (0..heads).step_by(3) {
            cancel.bail_if_cancelled()?;
            let page = |i: usize| {
                Page::pack(
                    &k[i].f_narrow(1, h, 3)?,
                    &v[i].f_narrow(1, h, 3)?,
                    self.paired,
                )
            };
            let first = page(0)?;
            let tail = (q.len() == 2).then(|| page(1)).transpose()?;
            for (query, output) in q.iter().zip(&outputs) {
                self.query_tiles(
                    &query.f_narrow(1, h, 3)?,
                    &first,
                    tail.as_ref(),
                    &output.f_narrow(1, h, 3)?,
                    cancel,
                )?;
            }
        }
        cancel.bail_if_cancelled()?;
        Ok(outputs)
    }

    pub(super) fn cached(
        &self,
        inputs: [&[Tensor]; 3],
        cancel: &CancellationScope,
    ) -> Result<Tensor> {
        let host = self
            .cached_pages(inputs, cancel)?
            .into_iter()
            .map(|part| part.f_to_device(Device::Cpu))
            .collect::<Result<Vec<_>, _>>()?;
        Ok(Tensor::f_cat(&host, 2)?)
    }

    /// Exercise a short last query tile and both sides of the device page
    /// split. Position 8,192 must contribute even to the first query.
    pub(super) fn verify_cached(&self, cancel: &CancellationScope) -> Result<()> {
        if self.batched {
            self.verify_batches(cancel)?;
        }
        let page = Tensor::f_zeros([1, 3, 8192, 128], OPTIONS)?;
        let tail = Tensor::f_zeros([1, 3, 1, 128], OPTIONS)?;
        let _ = page.f_narrow(3, 0, 1)?.f_fill_(100.)?;
        let _ = tail.f_narrow(3, 0, 1)?.f_fill_(100.)?;
        let queries = [page, tail];
        let keys = [queries[0].f_zeros_like()?, queries[1].shallow_clone()];
        let values = [queries[0].f_zeros_like()?, queries[1].f_ones_like()?];
        let result = self.cached([&queries, &keys, &values], cancel)?;
        ensure!(
            result.size4()? == (1, 3, 8193, 128) && result.f_equal(&result.f_ones_like()?)?,
            "Device page lost the selected last key"
        );
        ensure!(
            self.cached([&queries, &keys[..1], &values], cancel)
                .is_err()
                && self
                    .cached([&queries[1..], &keys[1..], &values[..1]], cancel)
                    .is_err(),
            "Accepted inconsistent resident pages"
        );
        Ok(())
    }

    /// Give each page eight different one-hot rows per head and select
    /// matching marker values. This also covers groups of eight and five
    /// pages followed by a 157-row tail and three padding rows.
    fn verify_batches(&self, cancel: &CancellationScope) -> Result<()> {
        cancel.bail_if_cancelled()?;
        let basis = Tensor::f_eye(128, (OPTIONS.0, Device::Cpu))?
            .f_mul_scalar(100.)?
            .f_view([1, 1, 128, 128])?
            .f_repeat([1, 3, 1, 1])?;
        let markers = Tensor::f_arange(3 * 128 * 128, (Kind::Float, Device::Cpu))?
            .f_remainder(113.)?
            .f_view([1, 3, 128, 128])?
            .f_to_kind(OPTIONS.0)?;
        let sequence = |input: &Tensor| -> Result<Tensor> {
            let mut list = Vec::new();
            for page in 0..14 {
                cancel.bail_if_cancelled()?;
                list.push(input.f_narrow(2, page * 8, 8)?.f_repeat([1, 1, 128, 1])?);
            }
            Ok(Tensor::f_cat(&list, 2)?.f_narrow(2, 0, 13_469)?)
        };
        let query = sequence(&basis)?;
        let expected = sequence(&markers)?;
        let actual = self.stream([&query, &basis, &markers], cancel)?;
        ensure!(
            actual.f_equal(&expected)?,
            "Incorrect query group order, pitch or tail"
        );
        Ok(())
    }

    /// The 33 selected rows straddle the 8,192 boundary or end on the
    /// final valid key. Per-head, per-channel values catch pitch mistakes.
    pub(super) fn verify_stream(&self, cancel: &CancellationScope) -> Result<()> {
        let cpu = (OPTIONS.0, Device::Cpu);
        let q = Tensor::f_eye(128, cpu)?
            .f_narrow(0, 0, 33)?
            .f_mul_scalar(100.)?
            .f_view([1, 1, 33, 128])?
            .f_repeat([1, 3, 1, 1])?;
        let expected = Tensor::f_arange(3 * 33 * 128, (Kind::Float, Device::Cpu))?
            .f_remainder(113.)?
            .f_view([1, 3, 33, 128])?
            .f_to_kind(OPTIONS.0)?;
        for (length, first) in [
            (33, 0),
            (4097, 4064),
            (4101, 4068),
            (8191, 8158),
            (8192, 8159),
            (8193, 8160),
            (13422, 13389),
            (13469, 8176),
            (13469, 13436),
        ] {
            let pad = [0, 0, first, length - first - 33];
            let k = q.f_constant_pad_nd(pad)?;
            let v = expected.f_constant_pad_nd(pad)?;
            let sharp = self.stream([&q, &k, &v], cancel)?;
            ensure!(sharp.f_equal(&expected)?, "Wrong split or final key row");
            let mean = self.stream([&q, &k.f_zeros_like()?, &v.f_ones_like()?], cancel)?;
            ensure!(
                mean.f_equal(&q.f_ones_like()?)?,
                "Wrong streamed normalization"
            );
            if length == 4101 {
                let query = q.f_to_device(OPTIONS.1)?;
                let key = k.f_to_device(OPTIONS.1)?;
                let value = v.f_to_device(OPTIONS.1)?;
                let actual = self.stream([&query, &key, &value], cancel)?;
                ensure!(
                    actual.f_to_device(Device::Cpu)?.f_equal(&expected)?,
                    "Wrong GPU cross-attention"
                );
            }
        }
        ensure!(
            self.stream([&q, &q, &q.f_narrow(2, 0, 32)?], cancel)
                .is_err(),
            "Accepted inconsistent key and value counts"
        );
        Ok(())
    }

    /// Known exact outputs with two distinct heads. Cover the next key
    /// tile's first item and the 1,029-token mask used by cross-attention.
    pub(super) fn verify(&self, cancel: &CancellationScope) -> Result<()> {
        let q = Tensor::f_eye(128, OPTIONS)?
            .f_narrow(0, 0, 32)?
            .f_mul_scalar(100.)?
            .f_view([1, 1, 32, 128])?
            .f_repeat([1, 2, 1, 1])?;
        let k = q.f_constant_pad_nd([0, 0, 1, 0])?;
        let v = Tensor::f_arange(2 * 33 * 128, (Kind::Float, Device::Cpu))?
            .f_remainder(61.)?
            .f_view([1, 2, 33, 128])?
            .f_to_kind(OPTIONS.0)?
            .f_to_device(OPTIONS.1)?;
        let expected = v.f_narrow(2, 1, 32)?;
        let flat = Tensor::f_zeros([1, 2, 1029, 128], OPTIONS)?;
        let one = flat.f_ones_like()?;
        let uniform = q.f_ones_like()?;
        for mode in [0, 15, 16, 21, 31, 32, 47, 48, 63] {
            let sharp = self.run([&q, &k, &v], mode, cancel)?;
            ensure!(
                sharp.f_equal(&expected)?,
                "Wrong CUDA attention row, channel or mask"
            );
            let mean = self.run([&q, &flat, &one], mode, cancel)?;
            ensure!(
                mean.f_equal(&uniform)?,
                "Wrong CUDA attention normalization"
            );
        }
        ensure!(
            self.run([&q.f_narrow(2, 0, 17)?, &k, &v], 21, cancel)?
                .f_equal(&expected.f_narrow(2, 0, 17)?)?,
            "Wrong partial query block"
        );
        ensure!(
            self.run([&q, &k, &v], 64, cancel).is_err(),
            "Unknown mode accepted"
        );
        ensure!(
            self.run([&q, &k, &q], 0, cancel).is_err(),
            "Inconsistent lengths accepted"
        );
        Ok(())
    }
}

impl Drop for Warp {
    fn drop(&mut self) {
        if let Err(error) = self.release() {
            tracing::error!(%error,"Failed to release private CUDA attention module");
        }
    }
}
