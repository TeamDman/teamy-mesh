/// Coarse latent positions in the body-centred cubic lattice, row major.
/// The first 15³ vertices exclude the domain boundary. The remaining 16³
/// samples lie at voxel centres. Coordinates are exactly representable.
#[must_use]
pub fn coarse_positions() -> Vec<[f32; 3]> {
    let mut points = Vec::with_capacity(7471);
    for (side, start) in [(15_u8, -0.875), (16, -0.9375)] {
        let coord = |v| start + f32::from(v) * 0.125;
        for x in 0..side {
            for y in 0..side {
                for z in 0..side {
                    points.push([coord(x), coord(y), coord(z)]);
                }
            }
        }
    }
    points
}
