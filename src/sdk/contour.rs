use arbitrary::Arbitrary;
use facet::Facet;

/// Surface extraction recipe for the native exporter.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Facet, Arbitrary)]
#[repr(u8)]
#[facet(rename_all = "kebab-case")]
pub enum Contour {
    /// Interpolate six tetrahedra per cell and weld shared crossings.
    #[default]
    Tetrahedra,
    /// Place one vertex at the mean of each cell's edge crossings.
    Dual,
    /// Close a one-cell shell around the original surface, retract by half a cell, then dual contour.
    Closing,
    /// Experimental tetrahedral graph cut, followed by half-cell erosion and dual contouring.
    Solid,
    /// Solid graph cut with eight-centroid distance sampling and device-order contouring.
    Band,
}
