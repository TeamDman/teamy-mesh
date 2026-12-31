use super::SIDE;
use super::camera::Camera;
use super::lanczos;
use super::pass::Pass;
use super::solid::Solid;
use crate::asset::cross;
use eyre::Result;
use teamy_cancellation::CancellationToken;

#[test]
fn orthographic_frames_are_right_handed_and_centered() {
    for camera in Camera::six() {
        assert_eq!(cross(camera.right, camera.up), camera.axis);
        assert_eq!(camera.project([0.; 3]), [255.5, 255.5, 0.]);
    }
}

#[test]
fn nearest_triangle_wins_regardless_of_draw_order() -> Result<()> {
    CancellationToken::new().with_scope(|cancel| {
        let camera = &Camera::six()[0];
        let points = vec![
            [-0.25, -0.25, -0.25],
            [-0.25, 0.25, -0.25],
            [-0.25, 0., 0.25],
            [0.25, -0.25, -0.25],
            [0.25, 0.25, -0.25],
            [0.25, 0., 0.25],
        ];
        let mut solid = Solid {
            points,
            faces: &[[0, 1, 2], [3, 4, 5]],
            normals: vec![camera.axis; 2],
            smooth: vec![camera.axis; 6],
        };
        let a = Pass::render(&solid, camera, &cancel)?;
        solid.faces = &[[3, 4, 5], [0, 1, 2]];
        let b = Pass::render(&solid, camera, &cancel)?;
        assert_eq!(a.position, b.position);
        assert_eq!(a.position[256 * SIDE + 256][0], 0.25);
        assert_eq!(a.depth[256 * SIDE + 256], 1.);
        assert_eq!(a.depth[0], 0.);
        assert_eq!(a.normal[0], [0.; 3]);
        assert_eq!(a.cosine[256 * SIDE + 256], 1.);
        Ok(())
    })
}

#[test]
fn transparent_colors_do_not_bleed_into_scaled_edges() -> Result<()> {
    CancellationToken::new().with_scope(|cancel| {
        let source = [[255, 0, 255, 0], [0, 255, 0, 255]];
        let crop = [0, 0, 2, 1];
        let scaled = lanczos::resize(&source, 2, crop, [7, 3], &cancel)?;
        assert!(scaled.iter().all(|p| p[0] == 0 && p[2] == 0));
        assert!(scaled.iter().any(|p| p[3] > 0 && p[3] < 255 && p[1] == 255));
        assert_eq!(lanczos::resize(&source, 2, crop, [2, 1], &cancel)?, source);
        Ok(())
    })
}
