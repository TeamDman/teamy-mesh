use arbitrary::Arbitrary;
use facet::Facet;
#[derive(Debug, Facet, Arbitrary, PartialEq)]
#[facet(rename_all = "kebab-case")]
#[repr(u8)]
pub enum StudioCommand {
    /// Check the selected model's GPU budget without starting a worker.
    Admission(super::admission::StudioAdmissionArgs),
    /// Open an empty model tab.
    New(super::new::StudioNewArgs),
    /// Open a resource by identity. Reuse its tab unless duplicate is selected.
    Open(super::open::StudioOpenArgs),
    /// Select a resource tab.
    Select(super::select::StudioSelectArgs),
    /// Close one resource tab.
    CloseTab(super::close_tab::StudioCloseTabArgs),
    /// Switch resource section or main page.
    Navigate(super::navigate::StudioNavigateArgs),
    /// Go back in the active tab.
    Back(super::back::StudioBackArgs),
    /// Go forward in the active tab.
    Forward(super::forward::StudioForwardArgs),
    /// Orbit, zoom, pan or change shading.
    View(super::view::StudioViewArgs),
    /// Inspect two intersecting faces and their UV coordinates, or clear the detail.
    Pair(super::pair::StudioPairArgs),
    /// Choose a second model, move the shared-camera divider or clear the comparison.
    Compare(super::compare::StudioCompareArgs),
    /// Select a weight path or machine, validate the current variant or restore discovery.
    Config(super::config::StudioConfigArgs),
    /// Show basic or advanced Rust export controls without changing generation settings.
    Controls(super::controls::StudioControlsArgs),
    /// Change generation settings on this tab.
    Settings(super::settings::StudioSettingsArgs),
    /// Set or replace the input PNG.
    Image(super::image::StudioImageArgs),
    /// Preview, adjust or save an edge-connected PNG mask.
    Cutout(super::cutout::StudioCutoutArgs),
    /// Select the output parent or reset to internal storage.
    Folder(super::folder::StudioFolderArgs),
    /// Open a revision or apply a Jobs action by ID.
    Job(super::job::StudioJobArgs),
    /// Prepare `Kandinsky3D` input and inspect the exact mask and token counts.
    Prepare(super::prepare::StudioPrepareArgs),
    /// Submit the current input and settings to the running worker.
    Generate(super::generate::StudioGenerateArgs),
    /// Export the active GLB or a PNG material map.
    Export(super::export::StudioExportArgs),
    /// Read the latest job state and refresh the selected asset.
    Refresh(super::refresh::StudioRefreshArgs),
}
