//! Check the isolated single-thread `PyTorch` recipe on fully synthetic
//! arrays. Every digest covers an entire contiguous little-endian buffer.
use super::dual::Dual;
use super::surface::Surface;
use crate::file_io;
use crate::sdk::Postprocess;
use eyre::Result;
use facet::Facet;
use teamy_cancellation::CancellationScope;
use teamy_cancellation::CancellationToken;

#[derive(Facet)]
struct Probe {
    observations: usize,
    dual: DualProbe,
    torch: String,
    device: String,
    pairs: usize,
    input_faces: usize,
    retained_faces: usize,
    retained_points: usize,
    input_sha256: String,
    faces_sha256: String,
    output_sha256: String,
}

#[derive(Facet)]
struct DualProbe {
    cells: usize,
    points: usize,
    split_points: usize,
    faces: usize,
    field_sha256: String,
    points_sha256: String,
    triangles_sha256: String,
    split_points_sha256: String,
    split_triangles_sha256: String,
    smooth_sha256: String,
}

fn probe() -> Result<Probe> {
    let packet: Probe = facet_json::from_str(include_str!("../../reference/postprocess.json"))?;
    assert_eq!(packet.torch, "2.11.0+cu128");
    assert_eq!(packet.device, "cpu");
    assert_eq!(packet.observations, 12);
    Ok(packet)
}

fn point_hash(points: &[[f32; 3]], cancel: &CancellationScope) -> Result<String> {
    let bytes: Vec<_> = points
        .iter()
        .flatten()
        .copied()
        .flat_map(f32::to_le_bytes)
        .collect();
    file_io::digest(&bytes, cancel)
}

fn face_hash(faces: &[[u32; 3]], cancel: &CancellationScope) -> Result<String> {
    let bytes: Vec<_> = faces
        .iter()
        .flatten()
        .copied()
        .flat_map(u32::to_le_bytes)
        .collect();
    file_io::digest(&bytes, cancel)
}

fn patch() -> Surface {
    let mut points = Vec::new();
    let mut faces = Vec::new();
    for y in 0_i16..17 {
        for x in 0_i16..17 {
            let height = (x + 3 * y + x * y) % 11 - 5;
            points.push([
                f32::from(x - 8) / 16.,
                f32::from(y - 8) / 16.,
                f32::from(height) / 64.,
            ]);
        }
    }
    for y in 0_u32..16 {
        for x in 0_u32..16 {
            let a = y * 17 + x;
            faces.extend([[a, a + 1, a + 17], [a + 1, a + 18, a + 17]]);
        }
    }
    points.extend([[1., 0., 0.], [1.5, 0., 0.], [1., 0.5, 0.], [1., 0., 0.5]]);
    faces.extend([
        [289, 291, 290],
        [289, 290, 292],
        [290, 291, 292],
        [291, 289, 292],
    ]);
    Surface { points, faces }
}

#[test]
fn trimming_and_all_twenty_pairs_match_isolated_torch() -> Result<()> {
    let expected = probe()?;
    CancellationToken::new().with_scope(|scope| -> Result<()> {
        let mut mesh = patch();
        assert_eq!(
            point_hash(&mesh.points[..289], &scope)?,
            expected.input_sha256
        );
        let counts = mesh.postprocess(Postprocess::TrimSmooth, |_, _| {}, &scope)?;
        assert_eq!(counts.input_triangles, expected.input_faces);
        assert_eq!(counts.smoothing_pairs, expected.pairs);
        assert_eq!(
            (counts.removed_components, counts.removed_triangles),
            (1, 4)
        );
        assert_eq!(mesh.points.len(), expected.retained_points);
        assert_eq!(mesh.faces.len(), expected.retained_faces);
        assert_eq!(face_hash(&mesh.faces, &scope)?, expected.faces_sha256);
        assert_eq!(point_hash(&mesh.points, &scope)?, expected.output_sha256);
        Ok(())
    })
}

fn samples() -> Vec<f32> {
    let mut field = Vec::with_capacity(17 * 17 * 17);
    for x in 0_i32..17 {
        for y in 0_i32..17 {
            for z in 0_i32..17 {
                let radius = (x - 6).pow(2) + (y - 7).pow(2) + (z - 8).pow(2);
                let solid =
                    radius <= 24 || matches!((x, y, z), (12, 12, 6) | (13, 13, 6) | (14, 14, 7));
                let distance = if (x + 2 * y + z) % 3 == 0 { 3. } else { 1. };
                field.push(if solid { -distance } else { distance });
            }
        }
    }
    field
}

#[test]
fn centroids_winding_and_touching_sheets_match_isolated_torch() -> Result<()> {
    let expected = probe()?.dual;
    CancellationToken::new().with_scope(|scope| -> Result<()> {
        let field = samples();
        assert_eq!(expected.cells, 16 * 16 * 16);
        let bytes: Vec<_> = field.iter().copied().flat_map(f32::to_le_bytes).collect();
        assert_eq!(file_io::digest(&bytes, &scope)?, expected.field_sha256);
        let mut mesh = Dual::extract(
            17,
            |_| true,
            |i| field[i],
            |v| v.map(|c| c / 16. - 0.5),
            &scope,
        )?;
        assert_eq!(mesh.points.len(), expected.points);
        assert_eq!(mesh.faces.len(), expected.faces);
        assert_eq!(point_hash(&mesh.points, &scope)?, expected.points_sha256);
        assert_eq!(face_hash(&mesh.faces, &scope)?, expected.triangles_sha256);
        mesh.separate_sheets(&scope)?;
        assert_eq!(mesh.points.len(), expected.split_points);
        assert_eq!(
            point_hash(&mesh.points, &scope)?,
            expected.split_points_sha256
        );
        assert_eq!(
            face_hash(&mesh.faces, &scope)?,
            expected.split_triangles_sha256
        );
        mesh.taubin(20, |_| {}, &scope)?;
        assert_eq!(point_hash(&mesh.points, &scope)?, expected.smooth_sha256);
        Ok(())
    })
}
