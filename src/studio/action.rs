use super::Compare;
use super::ConfigChange;
use super::ControlMode;
use super::CutoutChange;
use super::ExportTarget;
use super::Page;
use super::Resource;
use crate::preview::Camera;
use crate::sdk::Backend;
use crate::sdk::JobId;
use crate::sdk::Settings;
use facet::Facet;
use std::path::PathBuf;

/// Typed actions shared by the persistent session, live automation and native widgets.
#[derive(Clone, Debug, Facet)]
#[repr(u8)]
#[facet(rename_all = "kebab-case")]
pub enum Action {
    New,
    Open(Resource),
    Duplicate(Resource),
    Select(String),
    CloseTab(String),
    Navigate(Page),
    Back,
    Forward,
    Settings(Settings),
    Camera(Camera),
    Image(PathBuf),
    Cutout(CutoutChange),
    Folder(PathBuf),
    ClearFolder,
    Job(JobId),
    Generate,
    /// Recompute Kandinsky image conditioning without invoking a model.
    Prepare,
    Retry(JobId),
    Cancel(JobId),
    Export(ExportTarget),
    Configure(ConfigChange),
    Start(Backend),
    Stop,
    Admission,
    Refresh,
    Compare(Compare),
    Demo,
    Controls(ControlMode),
    /// Show a pair of intersecting faces by their original zero-based IDs.
    Pair([usize; 2]),
    ClearPair,
    /// Create a revision independent of all previous native checkpoints.
    StartOver(JobId),
    /// Select the revision's model and show its matching worker setup.
    JobSetup(JobId),
    /// Start a distinct texture revision from a saved Kandinsky shape.
    AddTextures(JobId),
}
