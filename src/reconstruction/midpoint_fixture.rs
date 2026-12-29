//! Independent fixtures for the midpoint reducer and its decision order.
use super::MidpointRound;
use super::surface::Surface;
use crate::file_io;
use eyre::Result;
use facet::Facet;
use teamy_cancellation::CancellationScope;
use teamy_cancellation::CancellationToken;

#[derive(Debug, Facet)]
struct Probe {
    torch: String,
    device: String,
    input_points_sha256: String,
    input_faces_sha256: String,
    output_points_sha256: String,
    output_faces_sha256: String,
    points: usize,
    faces: usize,
    rounds: Vec<MidpointRound>,
}

pub(super) fn torus() -> Result<Surface> {
    let mut arc = [[64_i16, 0], [59, 24], [45, 45], [24, 59]];
    let mut circle = Vec::new();
    for _ in 0..4 {
        circle.extend(arc);
        arc = arc.map(|[x, y]| [-y, x]);
    }
    let mut points = Vec::new();
    let mut faces = Vec::new();
    for i in 0_u16..16 {
        let [radial_x, radial_y] = circle[usize::from(i)];
        for j in 0_u16..16 {
            let [radius, height] = circle[usize::from(j)];
            let noise = i32::from(i) * 103
                + i32::from(j) * 57
                + i32::from(i * j) * 13
                + i32::from(j * j) * 43;
            let value = i16::try_from(noise % 97)?;
            points.push(
                [
                    (176 + radius) * radial_x + value - 48,
                    (176 + radius) * radial_y + (value * 7) % 91 - 45,
                    height * 64 + (value * 23) % 101 - 50,
                ]
                .map(|n| f32::from(n) / 32768.),
            );
            let first = u32::from(i * 16 + j);
            let across = u32::from((i + 1) % 16 * 16 + j);
            let above = u32::from(i * 16 + (j + 1) % 16);
            let diagonal = u32::from((i + 1) % 16 * 16 + (j + 1) % 16);
            faces.extend([[first, across, above], [above, across, diagonal]]);
        }
    }
    Ok(Surface { points, faces })
}

pub(super) fn digests(mesh: &Surface, cancel: &CancellationScope) -> Result<(String, String)> {
    let vertices: Vec<_> = mesh
        .points
        .iter()
        .flatten()
        .copied()
        .flat_map(f32::to_le_bytes)
        .collect();
    let indices: Vec<_> = mesh
        .faces
        .iter()
        .flatten()
        .copied()
        .flat_map(u32::to_le_bytes)
        .collect();
    Ok((
        file_io::digest(&vertices, cancel)?,
        file_io::digest(&indices, cancel)?,
    ))
}

#[test]
fn replay_midpoint_choices_and_terminal_mesh_on_torus() -> Result<()> {
    let reference: Probe = facet_json::from_str(include_str!("../../reference/midpoint.json"))?;
    assert_eq!(reference.device, "cpu");
    assert_eq!(reference.torch, "2.11.0+cu128");
    CancellationToken::new().with_scope(|cancel| -> Result<()> {
        let mut mesh = torus()?;
        assert_eq!(
            digests(&mesh, &cancel)?,
            (reference.input_points_sha256, reference.input_faces_sha256)
        );
        let mut counts = Vec::new();
        let rounds = mesh.midpoint(192, |left| counts.push(left), &cancel)?;
        assert_eq!(mesh.points.len(), reference.points);
        assert_eq!(mesh.faces.len(), reference.faces);
        assert!(counts.windows(2).all(|pair| pair[0] > pair[1]));
        assert_eq!(rounds, reference.rounds);
        assert_eq!(
            digests(&mesh, &cancel)?,
            (
                reference.output_points_sha256,
                reference.output_faces_sha256
            )
        );
        Ok(())
    })
}

#[test]
fn stop_midpoint_reduction_at_the_first_committed_round() -> Result<()> {
    let token = CancellationToken::new();
    token.with_scope(|cancel| -> Result<()> {
        let mut mesh = torus()?;
        let mut reports = 0;
        let result = mesh.midpoint(
            64,
            |_| {
                reports += 1;
                cancel.request_cancel("Stop after the first collapse round");
            },
            &cancel,
        );
        let _ = result.expect_err("stop at the first round");
        assert_eq!(reports, 1);
        assert!(mesh.faces.len() < 512 && mesh.faces.len() > 64);
        Ok(())
    })
}
