use super::super::warp::Warp;
use eyre::Result;
use eyre::ensure;
use std::ffi::c_void;
use std::ptr;
use tch::Device;
use tch::Kind;
use tch::Tensor;

unsafe extern "C" {
    fn mesh_geometry_run(
        owner: *mut c_void,
        first: *const c_void,
        second: *const c_void,
        output: *mut c_void,
        groups: i32,
        heads: i32,
        width: i32,
        pitch: i32,
        mode: i32,
    ) -> i32;
}

impl Warp {
    // Each input is [row, width] or [row, head, width]. Gaps between rows
    // are valid, including slices of fused projection tensors.
    fn rows(&self, input: &Tensor, second: Option<&Tensor>, mode: i32) -> Result<Tensor> {
        let shape = input.size();
        let stride = input.stride();
        let (groups, heads, width) = match (shape.as_slice(), stride.as_slice()) {
            ([n, w], [_, 1]) => (*n, 1, *w),
            ([n, h, w], [_, offset, 1]) if offset == w => (*n, *h, *w),
            _ => {
                eyre::bail!("Unsupported packed geometry layout {shape:?} with strides {stride:?}");
            }
        };
        let pitch = stride[0];
        // Only the narrow field projections use batches above the default.
        // Keep the independent 32-bit stride-product bound for every path.
        let limit = if heads == 1 && width <= 192 && pitch <= 384 {
            3_145_728
        } else {
            262_144
        };
        let cuda_half =
            |value: &Tensor| value.device() == Device::Cuda(0) && value.kind() == Kind::Half;
        ensure!(
            cuda_half(input)
                && (1..=limit).contains(&groups)
                && (0..=i64::from(i32::MAX) / groups).contains(&pitch)
                && (1..=24).contains(&heads)
                && (8..=8192).contains(&width)
                && width % 8 == 0
                && (heads * width..=32_768).contains(&pitch)
                && (mode == 2 || width <= 2048),
            "Invalid geometry kernel dimensions or precision"
        );
        let value = if let Some(other) = second {
            ensure!(cuda_half(other), "Invalid auxiliary tensor type");
            match mode {
                2 => {
                    ensure!(
                        other.size() == shape && other.stride() == stride,
                        "Unpaired activation projections"
                    );
                }
                3 | 4 => {
                    ensure!(
                        other.is_contiguous() && other.size1()? == width * i64::from(mode - 2),
                        "Invalid normalization scales"
                    );
                }
                _ => {
                    eyre::bail!("Unknown geometry operator");
                }
            }
            other.data_ptr().cast_const()
        } else {
            ensure!(matches!(mode, 0 | 1), "Missing second projection");
            ptr::null()
        };
        let output = Tensor::f_empty(shape.as_slice(), (Kind::Half, Device::Cuda(0)))?;
        let handle = self.geometry_handle()?;
        // SAFETY: the validated strides address exactly the borrowed tensor
        // elements. The output is fresh, contiguous and identically sized.
        // The driver synchronizes this stream before the borrows end.
        let status = unsafe {
            mesh_geometry_run(
                handle.as_ptr(),
                input.data_ptr(),
                value,
                output.data_ptr(),
                i32::try_from(groups)?,
                i32::try_from(heads)?,
                i32::try_from(width)?,
                i32::try_from(pitch)?,
                mode,
            )
        };
        ensure!(
            status == 0,
            "Geometry row kernel returned CUDA status {status}"
        );
        Ok(output)
    }

    pub(super) fn rms(&self, input: &Tensor) -> Result<Tensor> {
        self.rows(input, None, 0)
    }
    pub(super) fn affine(
        &self,
        input: &Tensor,
        scale: &Tensor,
        bias: Option<&Tensor>,
    ) -> Result<Tensor> {
        if let Some(shift) = bias {
            ensure!(
                shift.size() == scale.size(),
                "Inconsistent normalization bias"
            );
            self.rows(input, Some(&Tensor::f_cat(&[scale, shift], 0)?), 4)
        } else {
            self.rows(input, Some(scale), 3)
        }
    }
    pub(super) fn centered(&self, input: &Tensor) -> Result<Tensor> {
        self.rows(input, None, 1)
    }
    pub(super) fn swiglu(&self, gate: &Tensor, value: &Tensor) -> Result<Tensor> {
        self.rows(gate, Some(value), 2)
    }
}
