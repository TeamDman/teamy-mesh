use super::super::warp::Warp;
use eyre::Result;
use eyre::ensure;
use std::ffi::c_void;
use std::ptr;
use tch::Device;
use tch::Tensor;

unsafe extern "C" {
    fn mesh_geometry_field_run(
        handle: *mut c_void,
        operation: i32,
        packet: *const FieldCall,
        bytes: i32,
    ) -> i32;
}

#[repr(C)]
struct FieldCall {
    side: i32,
    items: i32,
    points: i32,
    corners: i32,
    data: [*mut c_void; 9],
}

impl Warp {
    /// # Safety
    /// Caller verifies operation-specific tensor shapes, element types
    /// and output ownership. Descriptors must cover all launch indices.
    pub(super) unsafe fn field_call(
        &self,
        operation: i32,
        shape: [i64; 4],
        args: &[&Tensor],
    ) -> Result<()> {
        let [side, items, points, corners] = shape;
        ensure!(
            args.len() <= 9
                && args
                    .iter()
                    .all(|arg| arg.device() == Device::Cuda(0) && arg.is_contiguous()),
            "Expected contiguous device tensors"
        );
        let mut packet = FieldCall {
            side: i32::try_from(side)?,
            items: i32::try_from(items)?,
            points: i32::try_from(points)?,
            corners: i32::try_from(corners)?,
            data: [ptr::null_mut(); 9],
        };
        for (arg, &tensor) in packet.data.iter_mut().zip(args) {
            *arg = tensor.data_ptr();
        }
        let kernel = self.geometry_handle()?;
        // SAFETY: all borrowed tensors and the stack packet outlive this
        // synchronous call. The caller has validated the kernel-specific data.
        let status = unsafe {
            mesh_geometry_field_run(
                kernel.as_ptr(),
                operation,
                &raw const packet,
                i32::try_from(size_of::<FieldCall>())?,
            )
        };
        ensure!(
            status == 0,
            "Field operation {operation} returned CUDA status {status}"
        );
        Ok(())
    }
}
