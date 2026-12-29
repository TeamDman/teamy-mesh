//! A vertical ray tests the closed boundary of a selected set of tetrahedra.
//! Projected cells keep probes local. A half-open rule assigns a ray through
//! a shared edge to just one triangle, independent of the input winding.
use super::surface::Surface;
use eyre::Result;
use eyre::ensure;
use std::mem::swap;
use teamy_cancellation::CancellationScope;

const SIDE: usize = 128;
const MAX_BIN: usize = 4096;
pub(super) struct SolidRays {
    bins: Vec<Vec<u32>>,
}

#[expect(
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    reason = "Clamp projected finite coordinates to the supported bin range"
)]
fn slot(value: f64) -> usize {
    ((value + 1.) * 64.).clamp(0., 127.) as usize
}

fn edge(a: [f64; 3], b: [f64; 3], point: [f64; 3]) -> f64 {
    (a[0] - point[0]) * (b[1] - point[1]) - (a[1] - point[1]) * (b[0] - point[0])
}
fn covered(a: [f64; 3], b: [f64; 3], value: f64) -> bool {
    value > 0. || (value == 0. && (b[1] > a[1] || (b[1] - a[1] == 0. && b[0] < a[0])))
}
fn hit([first, mut second, mut third]: [[f64; 3]; 3], point: [f64; 3]) -> bool {
    let area = edge(second, third, first);
    if area == 0. {
        return false;
    }
    if area < 0. {
        swap(&mut second, &mut third);
    }
    let u = edge(second, third, point);
    let v = edge(third, first, point);
    let w = edge(first, second, point);
    covered(second, third, u)
        && covered(third, first, v)
        && covered(first, second, w)
        && u * (first[2] - point[2]) + v * (second[2] - point[2]) + w * (third[2] - point[2]) > 0.
}

impl SolidRays {
    pub(super) fn index(
        sites: &[[f64; 3]],
        boundary: &Surface,
        cancel: &CancellationScope,
    ) -> Result<Self> {
        let mut bins = vec![Vec::new(); SIDE * SIDE];
        let mut entries = 0_usize;
        for (i, &face) in boundary.faces.iter().enumerate() {
            if i.is_multiple_of(256) {
                cancel.bail_if_cancelled()?;
            }
            let [a, b, c] = face.map(|j| sites[j as usize]);
            if edge(b, c, a) == 0. {
                continue;
            }
            let range = |k: usize| slot(a[k].min(b[k]).min(c[k]))..=slot(a[k].max(b[k]).max(c[k]));
            let id = u32::try_from(i)?;
            for x in range(0) {
                for y in range(1) {
                    if entries.is_multiple_of(16384) {
                        cancel.bail_if_cancelled()?;
                    }
                    entries += 1;
                    let bin = &mut bins[x * SIDE + y];
                    ensure!(
                        entries <= 8_000_000 && bin.len() < MAX_BIN,
                        "Excessively overlapping cut geometry"
                    );
                    bin.push(id);
                }
            }
        }
        Ok(Self { bins })
    }

    pub(super) fn inside(&self, sites: &[[f64; 3]], boundary: &Surface, point: [f32; 3]) -> bool {
        let ray = point.map(f64::from);
        let faces = &self.bins[slot(ray[0]) * SIDE + slot(ray[1])];
        let mut inside = false;
        for &i in faces {
            let tri = boundary.faces[i as usize].map(|v| sites[v as usize]);
            inside ^= hit(tri, ray);
        }
        inside
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use teamy_cancellation::CancellationToken;

    #[test]
    fn diagonal_intersections_have_one_owner_with_either_winding() {
        let a = [0., 0., 1.];
        let b = [1., 0., 1.];
        let c = [1., 1., 1.];
        let d = [0., 1., 1.];
        for x in [0.1, 0.5, 0.75, 0.95] {
            let ray = [x, x, 0.];
            assert_ne!(hit([a, b, c], ray), hit([a, c, d], ray));
            assert_ne!(hit([c, b, a], ray), hit([a, c, d], ray));
            assert!(!hit([a, b, c], [x, x, 2.]));
        }
    }

    #[test]
    fn a_tetrahedral_boundary_excludes_both_far_sides() -> Result<()> {
        CancellationToken::new().with_scope(|scope| -> Result<()> {
            let sites = [[0., 0., 0.], [1., 0., 0.], [0., 1., 0.], [0., 0., 1.]];
            let boundary = Surface {
                points: Vec::new(),
                faces: vec![[1, 2, 3], [0, 2, 3], [0, 1, 3], [0, 1, 2]],
            };
            let rays = SolidRays::index(&sites, &boundary, &scope)?;
            for z in [-0.3, 0.02, 0.25, 0.6, 1.01] {
                assert_eq!(
                    rays.inside(&sites, &boundary, [0.25, 0.25, z]),
                    (0.0..0.5).contains(&z)
                );
            }
            Ok(())
        })
    }
}
