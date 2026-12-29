use super::AssemblySession;
use super::closing::Closing;
use super::solid_rays::SolidRays;
use super::surface::Surface;
use crate::asset::add;
use crate::asset::dot;
use crate::asset::scale;
use crate::asset::sub;
use crate::sdk::Progress;
use eyre::Result;
use eyre::ensure;
use std::time::Duration;
use std::time::Instant;
use teamy_cancellation::CancellationScope;

/// The shell covers the first pitch. Between one and two pitches,
/// query the cut one more pitch along the nearest-point direction.
/// Across a sealed gap, the cut supplies both sign and magnitude.
pub(super) struct SolidGrid<'a> {
    pub(super) source: &'a Surface,
    pub(super) index: &'a AssemblySession,
    pub(super) boundary: &'a Surface,
    pub(super) sites: &'a [[f64; 3]],
}
impl SolidGrid<'_> {
    pub(super) fn close(
        &self,
        resolution: u32,
        mut field: Closing,
        mut progress: impl FnMut(&mut Progress, &str),
        cancel: &CancellationScope,
    ) -> Result<Closing> {
        let mut cut = Closing::new(resolution)?;
        ensure!(
            cut.values.len() == field.values.len(),
            "Inconsistent solid grid shape"
        );
        if field.device_order {
            let mut divided = Surface {
                points: self.boundary.points.clone(),
                faces: self.boundary.faces.clone(),
            };
            divided.bisect(4. * field.pitch, cancel)?;
            let mut index = AssemblySession::for_mesh(&divided, |_| {}, cancel)?;
            index.use_centroids(&divided, cancel)?;
            cut.distances(&divided, &index, false, &mut progress, cancel)?;
        } else {
            let index = AssemblySession::for_mesh(self.boundary, |_| {}, cancel)?;
            cut.distances(self.boundary, &index, false, &mut progress, cancel)?;
        }
        self.sign(&mut field, &cut, &mut progress, cancel)?;
        drop(cut);
        progress(&mut Progress::default(), "Contouring the solid shell");
        let offset = field.contour(cancel)?;
        let mut offset_index = AssemblySession::for_mesh(&offset, |_| {}, cancel)?;
        if field.device_order {
            offset_index.use_centroids(&offset, cancel)?;
        }
        field.distances(&offset, &offset_index, true, &mut progress, cancel)?;
        Ok(field)
    }

    fn sign(
        &self,
        field: &mut Closing,
        cut: &Closing,
        mut progress: impl FnMut(&mut Progress, &str),
        cancel: &CancellationScope,
    ) -> Result<()> {
        let rays = SolidRays::index(self.sites, self.boundary, cancel)?;
        let n = field.axis.len();
        let pitch = field.pitch;
        let mut stage = Progress {
            items_total: Some(u64::try_from(field.values.len())?),
            ..Progress::default()
        };
        let name = "Classifying solid grid corners";
        let mut last = Instant::now();
        progress(&mut stage, name);
        for (i, value) in field.values.iter_mut().enumerate() {
            if i.is_multiple_of(512) {
                cancel.bail_if_cancelled()?;
                if last.elapsed() >= Duration::from_millis(310) {
                    progress(&mut stage, name);
                    last = Instant::now();
                }
            }
            let at = [i / (n * n), i / n % n, i % n];
            let point = at.map(|k| field.axis[k]);
            let far = *value >= 2. * pitch;
            let magnitude = if far {
                cut.values[i]
            } else {
                (*value - pitch).abs()
            }
            .max(pitch * 1e-6);
            let inside = if at.contains(&0) || at.contains(&(n - 1)) {
                false
            } else if *value < pitch {
                true
            } else {
                let probe = if far {
                    point
                } else {
                    let closest = self.index.on_surface(self.source, point, cancel)?;
                    let delta = sub(point, closest);
                    let displacement = if field.device_order {
                        let length = super::triangle_region::squared(point, closest)
                            .sqrt()
                            .max(1e-12);
                        delta.map(|v| (v / length) * pitch)
                    } else {
                        scale(delta, pitch / dot(delta, delta).sqrt().max(1e-12))
                    };
                    add(point, displacement)
                };
                rays.inside(self.sites, self.boundary, probe)
            };
            *value = if inside { -magnitude } else { magnitude };
            stage.items_done += 1;
        }
        progress(&mut stage, name);
        cancel.bail_if_cancelled()?;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::super::cell_region::CellRegion;
    use super::super::tet_domain::TetDomain;
    use super::super::tetrahedral_costs::TetrahedralCosts;
    use super::*;
    use teamy_cancellation::CancellationToken;

    // A tetrahedron and one neighbor glued to its sloped face.
    const SITES: [[f64; 3]; 5] = [
        [-0.25, -0.25, -0.25],
        [0.25, -0.25, -0.25],
        [-0.25, 0.25, -0.25],
        [-0.25, -0.25, 0.25],
        [0.25, 0.25, 0.25],
    ];
    fn pair() -> TetDomain<'static> {
        TetDomain {
            sites: &SITES,
            cells: &[[0, 1, 2, 3], [4, 1, 2, 3]],
            neighbors: &[[2, 0, 0, 0], [1, 0, 0, 0]],
            enclosing: None,
        }
    }
    #[test]
    fn common_face_disappears_and_ties_choose_solid() -> Result<()> {
        CancellationToken::new().with_scope(|scope| -> Result<()> {
            let domain = pair();
            for (regions, labels, boundary) in [
                ([CellRegion::Shell, CellRegion::Free], [true, true], 6),
                ([CellRegion::Free; 2], [true, true], 6),
                ([CellRegion::Shell, CellRegion::Hull], [true, false], 4),
                ([CellRegion::Hull, CellRegion::Shell], [false, true], 4),
            ] {
                let choices = TetrahedralCosts::partition(domain, &regions, &scope)?;
                assert_eq!(choices, labels);
                let shell = domain.boundary(&choices, &scope)?;
                assert_eq!(shell.faces.len(), boundary);
                if boundary == 6 {
                    assert!(shell.faces.iter().all(|f| f.contains(&0) || f.contains(&4)));
                }
            }
            Ok(())
        })
    }
    #[test]
    fn solid_field_keeps_the_cavity_and_stays_closed_inside_the_box() -> Result<()> {
        CancellationToken::new().with_scope(|scope| -> Result<()> {
            let domain = pair();
            let boundary = domain.boundary(&[true, true], &scope)?;
            let source = domain.boundary(&[true, false], &scope)?;
            let index = AssemblySession::for_mesh(&source, |_| {}, &scope)?;
            let mut field = Closing::new(64)?;
            field.distances(&source, &index, false, |_, _| {}, &scope)?;
            let method = SolidGrid {
                source: &source,
                index: &index,
                boundary: &boundary,
                sites: domain.sites,
            };
            let field = method.close(64, field, |_, _| {}, &scope)?;
            let signed = |i: usize| field.values[(i * 65 + i) * 65 + i];
            assert!(signed(23_usize) < 0. && signed(32) < 0.);
            assert!(signed(0) > 0. && signed(55) > 0. && signed(64) > 0.);
            let surface = field.surface(&scope)?;
            assert!(surface.faces.len() > 4);
            Ok(())
        })
    }
    #[test]
    fn cancellation_during_classification_is_propagated() -> Result<()> {
        CancellationToken::new().with_scope(|scope| -> Result<()> {
            let domain = pair();
            let mesh = domain.boundary(&[true, true], &scope)?;
            let index = AssemblySession::for_mesh(&mesh, |_| {}, &scope)?;
            let _ = domain
                .classify(
                    &mesh,
                    &index,
                    0.015,
                    |_, _, _| {
                        scope.request_cancel("cancel tetrahedral distance");
                    },
                    &scope,
                )
                .expect_err("cancel classification");
            Ok(())
        })
    }
}
