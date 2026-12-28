use arbitrary::Arbitrary;
use facet::Facet;
#[derive(Debug, Facet, Arbitrary, PartialEq)]
#[facet(rename_all = "kebab-case")]
#[repr(u8)]
pub enum WindowCommand {
    /// List active native and headless windows with their session IDs.
    List(super::list::WindowListArgs),
    /// Launch a detached studio window. Use --headless for focus-free software rendering.
    Open(super::open::WindowOpenArgs),
    /// Show the selected window without activating it.
    Show(super::show::WindowShowArgs),
    /// Hide the selected window.
    Hide(super::hide::WindowHideArgs),
    /// Read the selected window state.
    Snapshot(super::snapshot::WindowSnapshotArgs),
    /// Close only the selected window.
    Close(super::close::WindowCloseArgs),
    /// Capture only the selected application frame as a new PNG.
    Capture(super::capture::WindowCaptureArgs),
    /// Resize the selected viewport and optionally change headless scale.
    Resize(super::resize::WindowResizeArgs),
}
