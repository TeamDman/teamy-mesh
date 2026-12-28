//! Profile-local semantic window IPC. No global listener or simulated input.
#[cfg(feature = "desktop")]
mod dispatch;
mod geometry;
mod launch;
mod operation;
mod reply;
mod request;
mod window;
mod windows;
#[cfg(feature = "desktop")]
pub(crate) use dispatch::respond;
pub use geometry::Geometry;
pub use launch::Launch;
pub use operation::Operation;
pub use reply::Reply;
pub use request::Request;
pub use window::Window;
pub use windows::Windows;
