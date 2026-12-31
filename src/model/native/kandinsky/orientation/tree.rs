use super::super::super::cuda_pass::CudaPass;
use super::super::super::warp::Warp;
use super::super::clean_mesh::CleanMesh;
use super::GPU;
use super::rays::Rays;
use crate::asset::OverlapBounds;
use crate::asset::OverlapNode;
use eyre::Result;
use eyre::ensure;
use tch::Kind;
use tch::Tensor;
use teamy_cancellation::CancellationScope;

pub(super) struct Tree {
    boxes: Tensor,
    nodes: Tensor,
    ids: Tensor,
    scale: Tensor,
    pub faces: Tensor,
    pub distance: f64,
    n: i64,
}

impl Tree {
    pub(super) fn build(
        mesh: &CleanMesh,
        pass: &CudaPass,
        cancel: &CancellationScope,
    ) -> Result<Self> {
        let faces = mesh.faces.len();
        ensure!(
            (4..=2_000_000).contains(&faces),
            "Invalid orientation face count"
        );
        let mut boxes = Vec::with_capacity(faces);
        let mut triangles = Vec::with_capacity(faces);
        for i in 0..faces {
            if i.is_multiple_of(8192) {
                pass.monitor(cancel)?;
            }
            let points = mesh.triangle(i);
            boxes.push(OverlapBounds::of(points));
            triangles.push(points);
        }
        let mut order = (0..faces).collect::<Vec<_>>();
        let mut tree = Vec::new();
        OverlapNode::append(&mut tree, &mut order, &boxes, 0, cancel)?;
        pass.monitor(cancel)?;
        let mut bounds = Vec::with_capacity(tree.len() * 2);
        let mut jump = Vec::with_capacity(tree.len());
        for (i, node) in tree.iter().enumerate() {
            if i.is_multiple_of(8192) {
                cancel.bail_if_cancelled()?;
            }
            ensure!(
                node.next > i && node.next <= tree.len() && node.range.end <= faces,
                "Invalid visibility traversal"
            );
            bounds.extend([node.bounds.low, node.bounds.high]);
            jump.push([
                i32::try_from(node.next)?,
                i32::try_from(node.range.start)?,
                i32::try_from(node.range.end)?,
            ]);
        }
        let ids = order
            .into_iter()
            .map(i32::try_from)
            .collect::<Result<Vec<_>, _>>()?;
        let tri = Tensor::f_from_slice(triangles.as_flattened().as_flattened())?
            .f_view([-1, 3, 3])?
            .f_to_device(GPU)?;
        let span = tri
            .f_amax([0, 1], false)?
            .f_sub(&tri.f_amin([0, 1], false)?)?
            .f_norm()?
            .f_double_value(&[])?;
        ensure!(span.is_finite() && span > 0., "Invalid ray scale");
        let offsets = [(span * 1e-6).max(1e-12), (span * 2.).max(1e-6)];
        Ok(Self {
            boxes: Tensor::f_from_slice(bounds.as_flattened())?.f_to_device(GPU)?,
            nodes: Tensor::f_from_slice(jump.as_flattened())?
                .f_view([-1, 3])?
                .f_to_device(GPU)?,
            ids: Tensor::f_from_slice(&ids)?.f_to_device(GPU)?,
            scale: Tensor::f_from_slice(&offsets)?.f_to_device(GPU)?,
            faces: tri,
            distance: (span * 1e-8).max(1e-12),
            n: i64::try_from(mesh.vertices.len())?,
        })
    }
    pub(super) fn votes(
        &self,
        rays: &Rays,
        kernel: &Warp,
        pass: &CudaPass,
        cancel: &CancellationScope,
        mut counted: impl FnMut(u64),
    ) -> Result<[i64; 2]> {
        let count = rays.ignored.size1()?;
        ensure!(
            count > 0
                && count % 2 == 0
                && rays.ignored.kind() == Kind::Int64
                && [&rays.origins, &rays.directions]
                    .into_iter()
                    .all(|t| t.size() == [count, 3] && t.kind() == Kind::Float),
            "Unexpected ray representation"
        );
        let output = Tensor::f_empty([count], (Kind::Int, GPU))?;
        let failed = Tensor::f_zeros([1], (Kind::Int, GPU))?;
        let dims = [self.n, self.faces.size3()?.0, self.nodes.size2()?.0];
        for begin in (0..count).step_by(8192) {
            pass.monitor(cancel)?;
            let n = (count - begin).min(8192);
            let buffers = [
                &self.boxes,
                &self.nodes,
                &self.ids,
                &self.faces,
                &rays.origins.f_narrow(0, begin, n)?,
                &rays.directions.f_narrow(0, begin, n)?,
                &rays.ignored.f_narrow(0, begin, n)?,
                &self.scale,
                &output.f_narrow(0, begin, n)?,
                &failed,
            ];
            // SAFETY: The tree is built from a validated permutation of
            // the face array. Every escape link advances and every leaf
            // indexes at most eight permuted faces. Ray slices have equal
            // lengths and only their corresponding output slice is written.
            unsafe { kernel.reduce_call(8, [dims[0], dims[1], dims[2], n], &buffers) }?;
            if (begin + n) % 131_072 == 0 || begin + n == count {
                ensure!(
                    failed.f_int64_value(&[0])? == 0,
                    "Ray traversal work limit reached"
                );
                counted(u64::try_from(begin + n)?);
            }
        }
        let votes = output
            .f_view([2, -1])?
            .f_sum_dim_intlist(&[1_i64][..], false, Kind::Int64)?;
        Ok([votes.f_int64_value(&[0])?, votes.f_int64_value(&[1])?])
    }
}
