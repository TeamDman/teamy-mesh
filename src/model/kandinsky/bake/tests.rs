use super::Layout;
use super::VIEW;
use super::confidence;
use super::edges;
use super::geometry::Geometry;
use super::projection::Projection;
use super::seam::Graph;
use crate::asset::Asset;
use eyre::Result;
use std::fs;
use teamy_cancellation::CancellationToken;

#[test]
fn layout_preserves_indexed_geometry_and_refuses_changed_data() -> Result<()> {
    CancellationToken::new().with_scope(|cancel| -> Result<()> {
        let points = [[0., 0., 0.], [1., 0., 0.], [1., 1., 0.], [0., 1., 0.]];
        let triangles = [[0, 1, 2], [0, 2, 3]];
        let bytes = Asset::encode_geometry(&points, &triangles, &cancel)?;
        let shape = Asset::decode(&bytes, &cancel)?;
        let temp = tempfile::tempdir()?;
        let dir = temp.path().join("layout");
        let result = Layout::write(&shape, &dir, &cancel)?;
        assert_eq!(result.faces.shape, [2, 3]);
        let verified = Layout::read(&dir, &cancel)?;
        for (ids, expected) in verified.faces.iter().zip(triangles) {
            assert_eq!(
                ids.map(|v| verified.points[v as usize]),
                expected.map(|v| points[v as usize])
            );
        }
        let normalized = Geometry::new(&verified, &cancel)?;
        assert!(
            normalized
                .positions
                .iter()
                .flatten()
                .all(|x| x.abs() <= 0.5)
        );
        let face = dir.join("faces.bin");
        let mut data = fs::read(&face)?;
        data[0] ^= 1;
        fs::write(face, data)?;
        let _ = Layout::read(&dir, &cancel).expect_err("Tampering must invalidate layout");
        let _ = Layout::write(&shape, &dir, &cancel).expect_err("Must preserve existing output");
        Ok(())
    })
}

#[test]
fn seam_edges_reconnect_uv_split_vertices() -> Result<()> {
    CancellationToken::new().with_scope(|scope| -> Result<()> {
        let layout = Layout {
            points: vec![
                [0., 0., 0.],
                [1., 0., 0.],
                [1., 1., 0.],
                [0., 0., 0.],
                [1., 1., 0.],
                [0., 1., 0.],
            ],
            uv: vec![[0., 0.]; 6],
            faces: vec![[0, 1, 2], [3, 4, 5]],
        };
        let graph = Graph::new(&layout, &scope)?;
        assert_eq!(graph.seams, 2);
        assert!(graph.neighbors[0].contains(&(3, 1.)));
        assert!(graph.neighbors[2].contains(&(4, 1.)));
        Ok(())
    })
}

#[test]
fn reject_hidden_surfaces_and_preserve_material_channel_order() -> Result<()> {
    CancellationToken::new().with_scope(|scope| -> Result<()> {
        let count = VIEW * VIEW;
        let points = vec![[0., 0., 0.25]; count];
        let matrix = [1., 0., 0., 0., 0., 1., 0., 0., 0., 0., 1., -1.5];
        let confidence = confidence::compute(0, &vec![1.; count], &vec![1.; count], &scope)?;
        let color = [0., 0.25, 1., 0.5, 0.125];
        let mut view = Projection::new(&points, matrix, confidence, vec![color; count], &scope)?;
        assert_eq!(view.sample([0., 0., 0.25]), Some((color, 1.)));
        assert_eq!(view.sample([0., 0., -0.25]), None);
        assert_eq!(view.sample([1., 0., 0.25]), None);
        assert_eq!(view.report.position_mismatch, 1);
        assert_eq!(view.report.outside_camera, 1);
        Ok(())
    })
}

#[test]
fn depth_edges_respect_borders_and_cancellation() -> Result<()> {
    CancellationToken::new().with_scope(|scope| -> Result<()> {
        let mut pixels = vec![0; VIEW * VIEW];
        for row in pixels.chunks_mut(VIEW) {
            row[VIEW / 2..].fill(255);
        }
        let sketch = edges::canny(&pixels, &scope)?;
        assert_eq!(sketch.iter().filter(|&&v| v).count(), VIEW);
        let broad = edges::grow(&sketch, 4);
        assert_eq!(broad.iter().filter(|&&v| v).count(), 9 * VIEW);
        scope.request_cancel("test");
        let _ = edges::canny(&pixels, &scope).expect_err("Stop on cancellation");
        Ok(())
    })
}
