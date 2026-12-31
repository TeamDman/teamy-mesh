use super::super::warp::Warp;
use super::incidence::Incidence;
use super::surface::Surface;
use eyre::Result;
use eyre::ensure;
use tch::Device;
use tch::Kind;
use tch::Tensor;
use teamy_cancellation::CancellationScope;

const DEVICE: Device = Device::Cuda(0);
const INDEX: (Kind, Device) = (Kind::Int, DEVICE);

/// One indexed snapshot. The two directed edges of any undirected
/// pair are stored against their endpoints, in increasing neighbor order.
pub(super) struct Rings {
    pub n: i64,
    pub m: i64,
    starts: Tensor,
    incident: Tensor,
    plane: Tensor,
    pub neighbors: Tensor,
    pub spans: Tensor,
    pub edges: Tensor,
}

impl Rings {
    pub(super) fn build(
        mesh: &Surface,
        quadric: &Tensor,
        first: bool,
        kernel: &Warp,
        cancel: &CancellationScope,
    ) -> Result<Self> {
        let Incidence {
            n,
            m,
            starts,
            incident,
            plane,
        } = Incidence::new(mesh, kernel, cancel)?;
        ensure!(
            quadric.kind() == Kind::Double && quadric.size2()? == (n, 10),
            "Invalid reduction quadric"
        );
        let size = [n, m, 0, i64::from(first)];
        let neighbors = Tensor::f_zeros([m * 6], (Kind::Int64, DEVICE))?;
        let spans = Tensor::f_empty([n, 2], INDEX)?;
        let forward = Tensor::f_empty([m * 6], (Kind::Bool, DEVICE))?;
        // SAFETY: each incidence can add at most two neighbors. The
        // quadric rows have ten independent symmetric coefficients each.
        unsafe {
            kernel.reduce_call(
                2,
                size,
                &[
                    &mesh.vertices,
                    &mesh.faces,
                    &starts,
                    &incident,
                    &neighbors,
                    &spans,
                    quadric,
                    &forward,
                ],
            )
        }?;
        cancel.bail_if_cancelled()?;
        let edges = neighbors.f_masked_select(&forward)?;
        ensure!(
            (1..=3 * m).contains(&edges.size1()?),
            "Invalid undirected edge count"
        );
        Ok(Self {
            n,
            m,
            starts,
            incident,
            plane,
            neighbors,
            spans,
            edges,
        })
    }

    pub(super) fn options(
        &self,
        mesh: &Surface,
        quadric: &Tensor,
        max: i64,
        kernel: &Warp,
        cancel: &CancellationScope,
    ) -> Result<(Tensor, Tensor, Tensor)> {
        let count = self.edges.size1()?;
        let target = Tensor::f_empty([count, 3], (Kind::Float, DEVICE))?;
        let costs = Tensor::f_empty([count], (Kind::Float, DEVICE))?;
        let valid = Tensor::f_empty([count], (Kind::Bool, DEVICE))?;
        // SAFETY: all incidence, span and neighbor indices come from
        // this snapshot. The kernel writes one result per candidate.
        unsafe {
            kernel.reduce_call(
                3,
                [self.n, self.m, count, 0],
                &[
                    &mesh.vertices,
                    &mesh.faces,
                    &self.starts,
                    &self.incident,
                    &self.plane,
                    &self.neighbors,
                    &self.spans,
                    quadric,
                    &self.edges,
                    &target,
                    &costs,
                    &valid,
                ],
            )
        }?;
        cancel.bail_if_cancelled()?;
        let ids = valid.f_nonzero()?.f_view([-1])?.f_to_kind(Kind::Int)?;
        let selected = if ids.size1()? > max {
            let values = costs.f_index_select(0, &ids)?;
            let order = values.f_argsort(0, false)?;
            ids.f_index_select(0, &order.f_narrow(0, 0, max)?)?
        } else {
            ids
        };
        Ok((target, costs, selected))
    }
}
