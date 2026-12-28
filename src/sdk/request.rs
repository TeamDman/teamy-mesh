use super::Settings;
use super::Task;
use std::path::PathBuf;
/// Caller-selected source and optional export root. The consumer stages only this file.
#[derive(Clone, Debug)]
pub struct Request {
    pub capability: Task,
    pub input: PathBuf,
    pub output: Option<PathBuf>,
    pub settings: Settings,
}
impl Request {
    #[must_use]
    pub fn generate(image: impl Into<PathBuf>, settings: Settings) -> Self {
        Self {
            capability: Task::GenerateMesh,
            input: image.into(),
            output: None,
            settings,
        }
    }
    #[must_use]
    pub fn inspect(glb: impl Into<PathBuf>) -> Self {
        Self {
            capability: Task::InspectMesh,
            input: glb.into(),
            output: None,
            settings: Settings::default(),
        }
    }
    #[must_use]
    pub fn with_output(mut self, destination: impl Into<PathBuf>) -> Self {
        self.output = Some(destination.into());
        self
    }
}
