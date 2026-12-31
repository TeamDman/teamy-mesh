use super::super::warp::Warp;
use eyre::Result;
use eyre::ensure;
use std::ffi::c_void;
use std::ptr;
use tch::Device;
use tch::Tensor;

unsafe extern "C" {
    fn mesh_reduce_run(
        handle: *mut c_void,
        operation: i32,
        packet: *const ReduceCall,
        bytes: i32,
    ) -> i32;
}

#[repr(C)]
struct ReduceCall {
    vertices: i32,
    faces: i32,
    edges: i32,
    count: i32,
    data: [*mut c_void; 12],
}

impl Warp {
    /// # Safety
    /// Tensors must be ordered and sized for this operation. In particular
    /// callers must validate the incidence prefix and bounded face indices.
    pub(super) unsafe fn reduce_call(
        &self,
        op: i32,
        shape: [i64; 4],
        args: &[&Tensor],
    ) -> Result<()> {
        let [vertices, faces, edges, count] = shape;
        ensure!(
            args.len() <= 12
                && args
                    .iter()
                    .all(|arg| arg.device() == Device::Cuda(0) && arg.is_contiguous()),
            "Invalid packed reduction tensors"
        );
        let mut packet = ReduceCall {
            vertices: i32::try_from(vertices)?,
            faces: i32::try_from(faces)?,
            edges: i32::try_from(edges)?,
            count: i32::try_from(count)?,
            data: [ptr::null_mut(); 12],
        };
        for (slot, value) in packet.data.iter_mut().zip(args) {
            *slot = value.data_ptr();
        }
        let kernel = self.geometry_handle()?;
        // SAFETY: operation-specific bounds are established by the caller.
        // This invocation synchronizes the stream before dropping any argument.
        let code = unsafe {
            mesh_reduce_run(
                kernel.as_ptr(),
                op,
                &raw const packet,
                i32::try_from(size_of::<ReduceCall>())?,
            )
        };
        ensure!(
            code == 0,
            "Surface operation {op} returned CUDA status {code}"
        );
        Ok(())
    }
}
