use super::AssemblyRequest;
use super::PostprocessReport;
use super::surface::Surface;
use crate::sdk::Contour;
use crate::sdk::Postprocess;
use crate::sdk::Reduction;

/// The session binds this recipe to the verified source and coordinate
/// frame. Atlas settings and material sampling only affect the next pass.
#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) struct Recipe {
    contour: Contour,
    remesh: u32,
    postprocess: Postprocess,
    reduction: Reduction,
    triangles: u32,
}

impl Recipe {
    pub(super) fn for_request(request: &AssemblyRequest) -> Option<Self> {
        (!request.preserve).then_some(Self {
            contour: request.contour,
            remesh: request.remesh,
            postprocess: request.postprocess,
            reduction: request.reduction,
            triangles: request.triangles,
        })
    }
}

/// One reduced surface in projection coordinates. Never retain texture
/// data or a mesh too large to fit the optional 16 MiB payload budget.
pub(super) struct ReducedSurface {
    pub(super) recipe: Recipe,
    pub(super) mesh: Surface,
    pub(super) details: PostprocessReport,
}

impl ReducedSurface {
    pub(super) fn capture(
        recipe: Recipe,
        mesh: &Surface,
        details: PostprocessReport,
    ) -> Option<Self> {
        let bytes = size_of_val(mesh.points.as_slice()) + size_of_val(mesh.faces.as_slice());
        (bytes <= 16 * 1024 * 1024).then(|| Self {
            recipe,
            mesh: mesh.clone(),
            details,
        })
    }
}

/// A cold export publishes its candidate only after a successful write.
/// A hit edits a separate copy, so cancellation cannot damage the cache.
pub(super) struct WorkingSurface {
    pub(super) mesh: Surface,
    pub(super) details: PostprocessReport,
    pub(super) reused: bool,
    pub(super) pending: Option<ReducedSurface>,
}
