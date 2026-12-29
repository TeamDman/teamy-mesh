use crate::sdk::NativeStage;

/// An allocation envelope attached to one owner. Only the fixed, weight-free
/// caddy adapter can request the export envelope during execution.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum GpuPass {
    Reference,
    Native(NativeStage),
    ReferenceExport,
}

impl GpuPass {
    pub(super) const fn native(self) -> Option<NativeStage> {
        match self {
            Self::Native(stage) => Some(stage),
            Self::Reference | Self::ReferenceExport => None,
        }
    }
}

impl From<Option<NativeStage>> for GpuPass {
    fn from(stage: Option<NativeStage>) -> Self {
        stage.map_or(Self::Reference, Self::Native)
    }
}
