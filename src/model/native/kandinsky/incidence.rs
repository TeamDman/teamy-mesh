use super::super::warp::Warp;
use super::surface::Surface;
use eyre::Result;
use eyre::ensure;
use tch::Device;
use tch::Kind;
use tch::Tensor;
use teamy_cancellation::CancellationScope;

pub(super) const FAN_LIMIT: usize = 256;
const DEVICE: Device = Device::Cuda(0);
const INDEX: (Kind, Device) = (Kind::Int, DEVICE);

/// Deterministic ranges into an unordered triangle incidence list. Each
/// original triangle has three distinct, in-bounds vertex indices.
pub(super) struct Incidence {
    pub n: i64,
    pub m: i64,
    pub starts: Tensor,
    pub incident: Tensor,
    pub plane: Tensor,
}

impl Incidence {
    pub(super) fn new(mesh: &Surface, kernel: &Warp, cancel: &CancellationScope) -> Result<Self> {
        cancel.bail_if_cancelled()?;
        let (n, d) = mesh.vertices.size2()?;
        let (m, t) = mesh.faces.size2()?;
        ensure!(
            d == 3
                && t == 3
                && mesh.faces.kind() == Kind::Int
                && mesh.vertices.kind() == Kind::Float
                && (3..=30_000_000).contains(&n)
                && (4..=60_000_000).contains(&m),
            "Invalid reduction inputs"
        );
        let size = [n, m, 0, 0];
        let degree = Tensor::f_zeros([n], INDEX)?;
        let plane = Tensor::f_empty([m, 4], (Kind::Float, DEVICE))?;
        let error = Tensor::f_zeros([1], INDEX)?;
        // SAFETY: the kernel validates the entire face before accessing
        // a vertex. Each incidence increments one of n 32-bit counts.
        unsafe {
            kernel.reduce_call(
                0,
                size,
                &[&mesh.vertices, &mesh.faces, &degree, &plane, &error],
            )
        }?;
        cancel.bail_if_cancelled()?;
        ensure!(
            error.f_int64_value(&[0])? == 0,
            "Invalid or repeated vertex ID"
        );
        ensure!(
            usize::try_from(degree.f_max()?.f_int64_value(&[])?)? <= FAN_LIMIT,
            "Unsupported vertex fan for surface reduction"
        );
        cancel.bail_if_cancelled()?;
        let starts = degree.f_cumsum(0, Kind::Int)?;
        let incident = Tensor::f_empty([m * 3], INDEX)?;
        // SAFETY: the previous pass verified all indices. Each count
        // decrements to the start of its slice, with no overlapping writes.
        unsafe { kernel.reduce_call(1, size, &[&mesh.faces, &starts, &incident]) }?;
        cancel.bail_if_cancelled()?;
        Ok(Self {
            n,
            m,
            starts,
            incident,
            plane,
        })
    }

    /// Return singleton boundary edges in their incident winding. A flat
    /// ring of three or more coincident faces is not a boundary.
    pub(super) fn boundary(
        &self,
        mesh: &Surface,
        kernel: &Warp,
        cancel: &CancellationScope,
    ) -> Result<Vec<[i32; 2]>> {
        cancel.bail_if_cancelled()?;
        let capacity = (3 * self.m).min(1_048_576);
        let count = Tensor::f_zeros([1], INDEX)?;
        let edges = Tensor::f_empty([capacity, 2], INDEX)?;
        // SAFETY: new checked every face index. Each of the 3*m directed
        // edges uses one incident range and writes only its reserved slot.
        unsafe {
            kernel.reduce_call(
                9,
                [self.n, self.m, 0, capacity],
                &[&mesh.faces, &self.starts, &self.incident, &count, &edges],
            )
        }?;
        cancel.bail_if_cancelled()?;
        let n = count.f_int64_value(&[0])?;
        ensure!(
            (0..=capacity).contains(&n),
            "Too many boundary edges to safely repair"
        );
        if n == 0 {
            return Ok(vec![]);
        }
        let mut pairs = vec![[0; 2]; usize::try_from(n)?];
        let cpu = edges.f_narrow(0, 0, n)?.f_to_device(Device::Cpu)?;
        cpu.f_copy_data(pairs.as_flattened_mut(), cpu.numel())?;
        Ok(pairs)
    }
}
