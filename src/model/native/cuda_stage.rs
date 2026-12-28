use crate::model::DecodeTarget;
use crate::model::Stage;
use crate::sdk::Backend;
use crate::sdk::NativeStage;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum CudaStage {
    Dino,
    DecodeStructure,
    Flow(Stage),
    Decode(DecodeTarget),
}
impl CudaStage {
    pub(super) fn supported(self, backend: Backend) -> bool {
        match self {
            Self::Dino | Self::DecodeStructure => backend == Backend::NativeCudaFull,
            Self::Flow(_) | Self::Decode(_) => backend.cuda(),
        }
    }
    pub(super) fn label(self) -> String {
        match self {
            Self::Dino => "Dino".into(),
            Self::DecodeStructure => "DecodeStructure".into(),
            Self::Flow(stage) => format!("{stage:?}"),
            Self::Decode(target) => format!("Decode{target:?}"),
        }
    }
    pub(super) fn scratch(self) -> &'static str {
        match self {
            Self::Dino
            | Self::DecodeStructure
            | Self::Flow(_)
            | Self::Decode(DecodeTarget::Cascade) => ".native-",
            Self::Decode(_) => ".decoded-",
        }
    }
    pub(super) fn output(self) -> String {
        match self {
            // These two passes publish directly into the private scratch.
            Self::Dino | Self::DecodeStructure => String::new(),
            Self::Flow(stage) => format!("flow-{stage:?}"),
            Self::Decode(target) => format!("decode-{target:?}"),
        }
    }
}

impl From<Stage> for CudaStage {
    fn from(value: Stage) -> Self {
        Self::Flow(value)
    }
}

impl From<CudaStage> for NativeStage {
    fn from(value: CudaStage) -> Self {
        match value {
            CudaStage::Dino => Self::Dino,
            CudaStage::DecodeStructure => Self::DecodeStructure,
            CudaStage::Flow(stage) => stage.into(),
            CudaStage::Decode(target) => target.into(),
        }
    }
}
