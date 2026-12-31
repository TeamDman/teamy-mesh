//! Native six-view texture conditioning.
mod align;
mod camera;
mod lanczos;
mod pass;
mod six_views;
mod solid;
mod view_report;
pub use six_views::SixViews;
pub use view_report::ViewReport;
const SIDE: usize = 512;
#[cfg(test)]
mod tests;
