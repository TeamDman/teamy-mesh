use super::super::warp::Warp;
use eyre::Result;
use eyre::ensure;
use std::ffi::c_void;
use std::ptr;
use tch::Device;
use tch::Kind;
use tch::Tensor;
use teamy_cancellation::CancellationScope;

unsafe extern "C" {
    fn mesh_geometry_grid_run(
        handle: *mut c_void,
        op: i32,
        side: i32,
        count: i32,
        cells: i32,
        width: i32,
        keys: *const c_void,
        occupied: *const c_void,
        mask: *mut c_void,
        rank: *const c_void,
        values: *const c_void,
        output: *mut c_void,
    ) -> i32;
}
const CUDA: (Kind, Device) = (Kind::Int, Device::Cuda(0));

fn valid(value: &Tensor, kind: Kind) -> bool {
    value.is_contiguous() && value.device() == Device::Cuda(0) && value.kind() == kind
}
fn status(code: i32) -> Result<()> {
    ensure!(
        code == 0,
        "Geometry grid kernel returned CUDA status {code}"
    );
    Ok(())
}

/// At most two dense bits per voxel, including the inclusive rank table.
/// The decoded keys are lexicographic, with z fastest.
pub(super) struct Grid {
    side: i32,
    cells: i32,
    mask: Tensor,
    rank: Tensor,
}

impl Grid {
    pub(super) fn len(&self) -> i64 {
        i64::from(self.cells)
    }
    pub(super) fn new(
        kernel: &Warp,
        side: i64,
        parents: &Tensor,
        active: &Tensor,
        limit: i64,
        cancel: &CancellationScope,
    ) -> Result<Self> {
        cancel.bail_if_cancelled()?;
        let count = parents.size1()?;
        ensure!(
            matches!(side, 128 | 256 | 512 | 1024)
                && (1..=20_000_000).contains(&count)
                && valid(parents, Kind::Int)
                && valid(active, Kind::Bool)
                && active.size2()? == (count, 8),
            "Invalid parent grid"
        );
        let words = side.pow(3) / 32;
        let mask = Tensor::f_zeros([words], CUDA)?;
        let counts = Tensor::f_empty([words], CUDA)?;
        let owner = kernel.geometry_handle()?.as_ptr();
        let side = i32::try_from(side)?;
        // SAFETY: one flag per child, one input key per parent and one
        // u32 per 32 possible child keys. Writes are clipped and atomic.
        status(unsafe {
            mesh_geometry_grid_run(
                owner,
                0,
                side,
                i32::try_from(count)?,
                0,
                0,
                parents.data_ptr(),
                active.data_ptr(),
                mask.data_ptr(),
                ptr::null(),
                ptr::null(),
                ptr::null_mut(),
            )
        })?;
        cancel.bail_if_cancelled()?;
        // SAFETY: counts and mask each own exactly words aligned int32s.
        status(unsafe {
            mesh_geometry_grid_run(
                owner,
                1,
                side,
                0,
                0,
                0,
                ptr::null(),
                ptr::null(),
                mask.data_ptr(),
                ptr::null(),
                ptr::null(),
                counts.data_ptr(),
            )
        })?;
        let rank = counts.f_cumsum(0, Kind::Int)?.f_contiguous()?;
        let cells = rank.f_int64_value(&[words - 1])?;
        ensure!(
            (1..=limit.min(20_000_000)).contains(&cells),
            "Dilated grid has {cells} rows, exceeding this stage budget of {limit}"
        );
        Ok(Self {
            side,
            cells: i32::try_from(cells)?,
            mask,
            rank,
        })
    }
    pub(super) fn keys(&self, kernel: &Warp) -> Result<Tensor> {
        let output = Tensor::f_empty([self.len()], CUDA)?;
        let handle = kernel.geometry_handle()?;
        // SAFETY: the immutable bitset's popcount is exactly the length
        // of this owned int32 destination. The launch completes on return.
        status(unsafe {
            mesh_geometry_grid_run(
                handle.as_ptr(),
                2,
                self.side,
                0,
                self.cells,
                0,
                ptr::null(),
                ptr::null(),
                self.mask.data_ptr(),
                self.rank.data_ptr(),
                ptr::null(),
                output.data_ptr(),
            )
        })?;
        Ok(output)
    }
    pub(super) fn neighbors(&self, kernel: &Warp, keys: &Tensor) -> Result<Tensor> {
        ensure!(
            valid(keys, Kind::Int) && keys.size1()? == self.len(),
            "Unexpected grid keys"
        );
        let output = Tensor::f_zeros([self.len(), 27], CUDA)?;
        let handle = kernel.geometry_handle()?;
        // SAFETY: each of the cells * 27 threads writes one owned index.
        // Key range is checked before the immutable bitset can be accessed.
        status(unsafe {
            mesh_geometry_grid_run(
                handle.as_ptr(),
                3,
                self.side,
                0,
                self.cells,
                0,
                keys.data_ptr(),
                ptr::null(),
                self.mask.data_ptr(),
                self.rank.data_ptr(),
                ptr::null(),
                output.data_ptr(),
            )
        })?;
        Ok(output)
    }
    pub(super) fn scatter(
        &self,
        kernel: &Warp,
        parents: &Tensor,
        active: &Tensor,
        values: &Tensor,
        output: &mut Tensor,
    ) -> Result<()> {
        let n = parents.size1()?;
        let (rows, width) = output.size2()?;
        ensure!(
            (1..=32768).contains(&n)
                && rows == self.len()
                && matches!(width, 96 | 192 | 384)
                && rows * width <= i64::from(i32::MAX)
                && valid(parents, Kind::Int)
                && valid(active, Kind::Bool)
                && active.size2()? == (n, 8)
                && valid(values, Kind::Half)
                && values.size3()? == (n, 8, width)
                && valid(output, Kind::Half),
            "Unexpected child feature layout"
        );
        let handle = kernel.geometry_handle()?;
        // SAFETY: unique sorted parents generate disjoint child rows.
        // Output is separately allocated. Every lookup checks its bounds.
        status(unsafe {
            mesh_geometry_grid_run(
                handle.as_ptr(),
                4,
                self.side,
                i32::try_from(n)?,
                self.cells,
                i32::try_from(width)?,
                parents.data_ptr(),
                active.data_ptr(),
                self.mask.data_ptr(),
                self.rank.data_ptr(),
                values.data_ptr(),
                output.data_ptr(),
            )
        })
    }
}
