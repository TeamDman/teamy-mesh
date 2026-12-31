use super::super::cuda_pass::CudaPass;
use super::super::warp::Warp;
use super::ReductionDigest;
use super::rings::Rings;
use super::surface::Surface;
use crate::sdk::EtaBasis;
use crate::sdk::Progress;
use eyre::Result;
use eyre::ensure;
use std::fs;
use std::path::Path;
use std::time::Instant;
use tch::Device;
use tch::Kind;
use tch::Tensor;
use teamy_cancellation::CancellationScope;

const DEVICE: Device = Device::Cuda(0);
const INDEX: (Kind, Device) = (Kind::Int, DEVICE);

pub(super) struct Reduction<'a> {
    pub pass: &'a CudaPass,
    pub kernel: &'a Warp,
    pub cancel: &'a CancellationScope,
    pub goal: i64,
    pub capture: Option<(u32, &'a Path)>,
}
impl Reduction<'_> {
    // Check the CPU input before requesting a device, then the repaired
    // surface again before allocating its incidence and quadric buffers.
    pub(super) fn check_budget(mesh: &Surface) -> Result<()> {
        let faces = i128::from(mesh.faces.size2()?.0);
        let vertices = i128::from(mesh.vertices.size2()?.0);
        ensure!(
            faces * 340 + vertices * 160 <= 10 * 1024 * 1024 * 1024,
            "Reduction workspace exceeds the guarded device budget"
        );
        Ok(())
    }

    fn winners(&self, rings: &Rings, mesh: &Surface, quadric: &Tensor) -> Result<Option<Tensor>> {
        let max = (rings.m - self.goal + 1) / 2;
        let (target, costs, mut active) =
            rings.options(mesh, quadric, max, self.kernel, self.cancel)?;
        self.pass.block(self.cancel)?;
        let edges = rings.edges.size1()?;
        let used = Tensor::f_zeros([rings.n], INDEX)?;
        let link = Tensor::f_full([rings.n], -1, INDEX)?;
        let votes = Tensor::f_full([rings.n], -1, (Kind::Int64, DEVICE))?;
        let hits = Tensor::f_zeros([1], INDEX)?;
        for wave in 0..4 {
            let count = active.size1()?;
            if count == 0 {
                break;
            }
            let size = [rings.n, rings.m, edges, count];
            let buffers = [
                &active,
                &rings.edges,
                &rings.neighbors,
                &rings.spans,
                &costs,
                &votes,
                &used,
                &link,
                &mesh.vertices,
                &target,
                quadric,
                &hits,
            ];
            self.pass.monitor(self.cancel)?;
            // SAFETY: active holds only checked proposal IDs. Vote and
            // flag buffers have exactly one entry per vertex. The claim
            // covers both one-rings, so accepted writes are disjoint.
            unsafe { self.kernel.reduce_call(4, size, &buffers) }?;
            self.cancel.bail_if_cancelled()?;
            // SAFETY: the same immutable vote snapshot selects mutually
            // disjoint endpoint pairs and only their owners update them.
            unsafe { self.kernel.reduce_call(5, size, &buffers) }?;
            if wave == 3 {
                break;
            }
            self.cancel.bail_if_cancelled()?;
            // SAFETY: each proposal reads the reservation map from the
            // last complete wave and may clear only its own entry.
            unsafe { self.kernel.reduce_call(6, size, &buffers) }?;
            active = active.f_masked_select(&active.f_ge(0)?)?;
            let mut reset = votes.shallow_clone();
            let _ = reset.f_fill_(-1)?;
        }
        let selected = hits.f_int64_value(&[0])?;
        ensure!(
            (0..=max).contains(&selected),
            "Invalid number of accepted edge collapses"
        );
        Ok((selected > 0).then_some(link))
    }
    fn compact(&self, mesh: &mut Surface, quadric: &mut Tensor, link: &Tensor) -> Result<()> {
        let n = mesh.vertices.size2()?.0;
        let m = mesh.faces.size2()?.0;
        let keep = link.f_lt(0)?;
        let rank = keep.f_cumsum(0, Kind::Int)?;
        let valid = Tensor::f_empty([m], (Kind::Bool, DEVICE))?;
        // SAFETY: the selected links are disjoint and point to surviving
        // endpoints. Each thread updates one face and one flag.
        unsafe {
            self.kernel
                .reduce_call(7, [n, m, 0, 0], &[&mesh.faces, link, &rank, &valid])
        }?;
        self.cancel.bail_if_cancelled()?;
        mesh.faces = mesh
            .faces
            .f_index_select(0, &valid.f_nonzero()?.f_view([-1])?)?;
        let vertices = keep.f_nonzero()?.f_view([-1])?;
        mesh.vertices = mesh.vertices.f_index_select(0, &vertices)?;
        *quadric = quadric.f_index_select(0, &vertices)?;
        ensure!(
            (4..m).contains(&mesh.faces.size2()?.0),
            "Invalid reduced surface"
        );
        self.pass.block(self.cancel)
    }
    pub(super) fn simplify(
        &self,
        mesh: &mut Surface,
        notify: &mut impl FnMut(&Progress),
        mut trace: Option<&mut Vec<ReductionDigest>>,
    ) -> Result<u32> {
        let initial = mesh.faces.size2()?.0;
        let n = mesh.vertices.size2()?.0;
        Self::check_budget(mesh)?;
        self.pass
            .before("Kandinsky3D triangle reduction", self.cancel)?;
        let mut quadric = Tensor::f_empty([n, 10], (Kind::Double, DEVICE))?;
        let mut progress = Progress {
            items_total: Some(u64::try_from((initial - self.goal).max(0))?),
            eta_basis: EtaBasis::Items,
            phase: "Kandinsky3D triangles removed".into(),
            ..Progress::default()
        };
        let started = Instant::now();
        notify(&progress);
        let mut rounds = 0_u32;
        if let Some(log) = &mut trace {
            log.push(ReductionDigest::measure(0, mesh, self.pass, self.cancel)?);
        }
        while mesh.faces.size2()?.0 > self.goal && rounds < 512 {
            self.pass.monitor(self.cancel)?;
            let rings = Rings::build(mesh, &quadric, rounds == 0, self.kernel, self.cancel)?;
            self.pass.block(self.cancel)?;
            let Some(link) = self.winners(&rings, mesh, &quadric)? else {
                break;
            };
            drop(rings);
            self.compact(mesh, &mut quadric, &link)?;
            rounds += 1;
            if let Some((round, output)) = self.capture
                && rounds == round
                && let Some(log) = &mut trace
            {
                // Write snapshots only for the diagnostic CLI. Preserve the
                // exact row order and decoder axes before cleanup or baking.
                fs::create_dir_all(output)?;
                self.pass.monitor(self.cancel)?;
                let vertices = Surface::write_tensor(
                    output,
                    &format!("round_{round}_vertices"),
                    &mesh.vertices,
                    self.cancel,
                )?;
                self.pass.monitor(self.cancel)?;
                let faces = Surface::write_tensor(
                    output,
                    &format!("round_{round}_faces"),
                    &mesh.faces,
                    self.cancel,
                )?;
                log.push(ReductionDigest {
                    round,
                    vertices: mesh.vertices.size2()?.0,
                    faces: mesh.faces.size2()?.0,
                    vertices_sha256: vertices.sha256,
                    faces_sha256: faces.sha256,
                });
            } else if let Some(log) = &mut trace
                && rounds <= 64
                && rounds.is_power_of_two()
            {
                log.push(ReductionDigest::measure(
                    rounds,
                    mesh,
                    self.pass,
                    self.cancel,
                )?);
            }
            let remaining = mesh.faces.size2()?.0;
            progress.items_done = u64::try_from(initial - remaining)?;
            progress.phase = format!("Kandinsky3D reduction · {remaining} triangles");
            progress.measure(started.elapsed());
            notify(&progress);
        }
        if let Some(log) = trace
            && log.last().is_some_and(|v| v.round != rounds)
        {
            log.push(ReductionDigest::measure(
                rounds,
                mesh,
                self.pass,
                self.cancel,
            )?);
        }
        Ok(rounds)
    }
}
