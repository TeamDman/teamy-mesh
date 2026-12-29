use super::gpu_pass::GpuPass;
use super::request::CaptureMode;

/// Match the pinned container program, mounts and GPU budget in one decision.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Launch {
    Inference(Option<CaptureMode>),
    ExportOnly { partition: bool },
}

impl Launch {
    pub(super) const fn export_only(self) -> bool {
        matches!(self, Self::ExportOnly { .. })
    }
    pub(super) const fn pass(self) -> GpuPass {
        match self {
            Self::Inference(_) => GpuPass::Reference,
            Self::ExportOnly { .. } => GpuPass::ReferenceExport,
        }
    }
}
