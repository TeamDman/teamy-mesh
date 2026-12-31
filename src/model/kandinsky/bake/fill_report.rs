use super::Layout;
use super::Pixel;
use super::SIZE;
use super::front::Front;
use super::inpaint::local;
use super::merge::Merge;
use super::patches::Patches;
use super::raster::Raster;
use super::seam::Graph;
use eyre::Result;
use eyre::ensure;
use facet::Facet;
use teamy_cancellation::CancellationScope;

#[derive(Debug, Facet)]
pub struct FillReport {
    pub patches: u32,
    pub barrier_texels: usize,
    pub seam_links: usize,
    pub local_texels: usize,
    pub reachable_vertices: usize,
    pub graph_texels: usize,
    pub remaining_surface_texels: usize,
    pub border_texels: usize,
}

#[expect(
    clippy::cast_sign_loss,
    clippy::cast_possible_truncation,
    reason = "Reference conversion truncates clipped RGB and PBR values to bytes"
)]
fn quantize(c: [f32; 5]) -> Pixel {
    c.map(|v| (255. * v).clamp(0., 255.) as u8)
}

impl Merge {
    pub(super) fn fill(
        &self,
        mesh: &Layout,
        field: &Raster,
        cancel: &CancellationScope,
    ) -> Result<(Vec<Pixel>, FillReport)> {
        let mut pixels = Vec::with_capacity(self.color.len());
        for chunk in self.color.chunks(8192) {
            cancel.bail_if_cancelled()?;
            pixels.extend(chunk.iter().copied().map(quantize));
        }
        let mut fixed = self.observed.clone();
        let Patches {
            labels,
            count,
            barriers,
        } = Patches::new(mesh, field, cancel)?;
        let local_texels = local(&mut pixels, &mut fixed, &labels, count, cancel)?;
        drop(labels);
        let graph = Graph::new(mesh, cancel)?;
        let (reachable_vertices, graph_texels) =
            graph.fill(mesh, field, &mut pixels, &mut fixed, &self.observed, cancel)?;
        let seam_links = graph.seams;
        drop(graph);
        let remaining_surface_texels = field
            .faces
            .iter()
            .zip(&fixed)
            .filter(|&(&face, &known)| face >= 0 && !known)
            .count();
        let border_texels = Front::new(&mut pixels, SIZE).fill(&fixed, cancel)?;
        for (i, &v) in pixels.iter().enumerate() {
            if i.is_multiple_of(8192) {
                cancel.bail_if_cancelled()?;
            }
            ensure!(
                !self.observed[i] || v == quantize(self.color[i]),
                "Fill altered an observed texel"
            );
        }
        Ok((
            pixels,
            FillReport {
                patches: count,
                barrier_texels: barriers,
                seam_links,
                local_texels,
                reachable_vertices,
                graph_texels,
                remaining_surface_texels,
                border_texels,
            },
        ))
    }
}
