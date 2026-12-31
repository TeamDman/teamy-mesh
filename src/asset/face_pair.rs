use super::Asset;
use super::overlap_kind::OverlapKind;
use super::triangle_intersection::classify;
use super::triangle_intersection::segment;
use super::triangle_intersection::triangle;
use super::triangle_intersection::valid;
use eyre::Result;
use eyre::ensure;
use eyre::eyre;
use facet::Facet;

/// A selected overlap in the original GLB primitive. Coordinates and
/// texture coordinates have the same corner order as the two faces.
#[derive(Debug, Clone, PartialEq, Facet)]
pub struct FacePair {
    pub faces: [usize; 2],
    pub positions: [[[f64; 3]; 3]; 2],
    pub uv: [[[f64; 2]; 3]; 2],
    pub coplanar_overlap: bool,
    pub uv_overlap: bool,
    /// The common segment of two noncoplanar intersecting triangles.
    pub crossing: Option<[[f64; 3]; 2]>,
}

impl Asset {
    /// Inspect a selected pair without scanning other faces or reloading the GLB.
    /// Face IDs are zero based. The order is preserved in the result.
    ///
    /// # Errors
    /// Returns an error if either face is missing, the pair repeats a face,
    /// or neither the surface nor the UV interiors intersect.
    pub fn overlap_pair(&self, faces: [usize; 2]) -> Result<FacePair> {
        ensure!(faces[0] != faces[1], "Choose two distinct faces");
        let face = |id: usize| {
            self.faces
                .get(id)
                .copied()
                .ok_or_else(|| eyre!("No face with ID {id}"))
        };
        let indices = [face(faces[0])?, face(faces[1])?];
        let positions = indices.map(|f| triangle(&self.positions, f));
        let charts = indices.map(|f| triangle(&self.uv, f));
        let [a, b] = positions;
        let surface = if valid(a) && valid(b) {
            classify(a, b, false)
        } else {
            None
        };
        let [s, t] = charts;
        let uv_overlap = valid(s) && valid(t) && classify(s, t, true).is_some();
        ensure!(
            surface.is_some() || uv_overlap,
            "These faces do not overlap in either audit"
        );
        let crossing = segment(a, b);
        ensure!(
            crossing.is_some() == (surface == Some(OverlapKind::Crossing)),
            "Missing crossing segment"
        );
        Ok(FacePair {
            faces,
            positions,
            uv: charts.map(|chart| chart.map(|[u, v, _]| [u, v])),
            coplanar_overlap: surface == Some(OverlapKind::Coplanar),
            uv_overlap,
            crossing,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use image::RgbImage;

    #[test]
    fn pair_uses_original_ids_and_distinguishes_surface_and_map() -> Result<()> {
        let mut asset = Asset {
            positions: vec![
                [0., 0., 0.],
                [1., 0., 0.],
                [0., 1., 0.],
                [0.25, 0.25, -1.],
                [0.25, 0.25, 1.],
                [0.25, 0.75, 0.],
            ],
            faces: vec![[0, 1, 2], [3, 4, 5], [1, 0, 2]],
            uv: vec![[0., 0.], [1., 0.], [0., 1.], [1., 0.], [1., 1.], [0., 1.]],
            normals: vec![[0., 0., 1.]; 6],
            base: RgbImage::new(1, 1),
            surface: RgbImage::new(1, 1),
            factors: [1., 1.],
            has_material: true,
            double_sided: true,
            generator: None,
            bytes: 0,
        };
        let hit = asset.overlap_pair([1, 0])?;
        assert_eq!(hit.faces, [1, 0]);
        assert_eq!(hit.positions[0][0], [0.25, 0.25, -1.]);
        assert_eq!(hit.crossing, Some([[0.25, 0.25, 0.], [0.25, 0.75, 0.]]));
        assert!(!hit.coplanar_overlap && !hit.uv_overlap);
        let flat = asset.overlap_pair([0, 2])?;
        assert!(flat.coplanar_overlap && flat.uv_overlap && flat.crossing.is_none());
        let _ = asset.overlap_pair([0, 0]).expect_err("repeated ID");
        let _ = asset.overlap_pair([0, 3]).expect_err("absent ID");
        for point in &mut asset.positions[3..] {
            point[2] += 2.;
        }
        let _ = asset.overlap_pair([0, 1]).expect_err("separate faces");
        asset.uv[4] = [0., 0.];
        let uv = asset.overlap_pair([0, 1])?;
        assert!(uv.uv_overlap && !uv.coplanar_overlap && uv.crossing.is_none());
        Ok(())
    }
}
