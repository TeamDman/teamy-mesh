//! The operator fixture stores hashes and numeric checks, never UV inputs.
use super::midpoint_fixture::digests;
use super::midpoint_fixture::torus;
use super::pec::Pec;
use super::uv_patch::UvPatch;
use crate::file_io;
use eyre::Result;
use facet::Facet;
use teamy_cancellation::CancellationScope;
use teamy_cancellation::CancellationToken;

#[derive(Facet)]
struct Fixture {
    torch: String,
    device: String,
    input_faces_sha256: String,
    chart_bounds: Vec<usize>,
    coarse_sha256: String,
    labels_sha256: String,
    charts: usize,
    sizes: Vec<usize>,
    rms: Vec<f64>,
    peak: Vec<f64>,
    reversed_faces: Vec<usize>,
    zero_area: Vec<usize>,
    solved: Vec<ReferenceMap>,
}

#[derive(Facet)]
struct ReferenceMap {
    chart: usize,
    pins: [usize; 2],
    uv: Vec<[f64; 2]>,
}

fn aligned(uv: &[[f64; 2]], [a, b]: [usize; 2]) -> Vec<[f64; 2]> {
    let origin = uv[a];
    let horizontal = uv[b][0] - origin[0];
    let vertical = uv[b][1] - origin[1];
    let length = horizontal * horizontal + vertical * vertical;
    assert!(length > 1e-16);
    uv.iter()
        .map(|p| {
            let dx = p[0] - origin[0];
            let dy = p[1] - origin[1];
            [
                (dx * horizontal + dy * vertical) / length,
                (dy * horizontal - dx * vertical) / length,
            ]
        })
        .collect()
}

impl ReferenceMap {
    fn compare(&self, patch: &mut UvPatch, cancel: &CancellationScope) -> Result<()> {
        assert_eq!(patch.pins(cancel)?, self.pins);
        assert_eq!(self.uv.len(), patch.uv.len());
        let original = patch.uv.clone();
        let mut empty = 0;
        assert!(!patch.conform(&mut empty, cancel)?);
        assert_eq!(original, patch.uv);
        let mut work = 1_000_000;
        assert!(patch.conform(&mut work, cancel)?);
        assert!(work < 1_000_000);
        let reference = aligned(&self.uv, self.pins);
        let measured = aligned(&patch.uv, self.pins);
        let peak = reference
            .iter()
            .flatten()
            .zip(measured.iter().flatten())
            .map(|(a, b)| (a - b).abs())
            .fold(0., f64::max);
        assert!(
            peak <= 2e-6,
            "Chart {} has peak UV error {peak}",
            self.chart
        );
        Ok(())
    }
}

fn digest(labels: &[usize], cancel: &CancellationScope) -> Result<String> {
    let mut values = Vec::with_capacity(labels.len() * 4);
    for &label in labels {
        values.extend(u32::try_from(label)?.to_le_bytes());
    }
    file_io::digest(&values, cancel)
}

#[test]
fn replay_parallel_chart_merges_and_projection_on_irregular_torus() -> Result<()> {
    let fixture: Fixture = facet_json::from_str(include_str!("../../reference/pec.json"))?;
    CancellationToken::new().with_scope(|cancel| -> Result<()> {
        let mesh = torus()?;
        assert_eq!(fixture.torch, "2.11.0+cu128");
        assert_eq!(fixture.device, "cpu");
        assert_eq!(digests(&mesh, &cancel)?.1, fixture.input_faces_sha256);
        let mut groups = Pec::new(&mesh, &cancel)?;
        let mut bounds = Vec::new();
        groups.collapse(|bound| bounds.push(bound), &cancel)?;
        assert_eq!(bounds, fixture.chart_bounds);
        let _ = groups.compact(&cancel)?;
        assert_eq!(digest(&groups.labels, &cancel)?, fixture.coarse_sha256);
        let count = groups.absorb(&cancel)?;
        assert_eq!(count, fixture.charts);
        assert_eq!(digest(&groups.labels, &cancel)?, fixture.labels_sha256);
        let mut charts = vec![Vec::new(); count];
        for (face, id) in groups.labels.into_iter().enumerate() {
            charts[id].push(face);
        }
        let mut rejected = Vec::new();
        for (id, faces) in charts.iter().enumerate() {
            assert_eq!(faces.len(), fixture.sizes[id]);
            let mut patch = UvPatch::project(&mesh, faces, &cancel)?;
            assert_eq!(patch.vertices.len(), patch.uv.len());
            assert_eq!(patch.faces.len(), faces.len());
            let metrics = &patch.metrics;
            let minority = metrics.negative.min(faces.len() - metrics.negative);
            assert_eq!(minority, fixture.reversed_faces[id]);
            assert_eq!(metrics.zero, fixture.zero_area[id]);
            assert!(
                (metrics.rms - fixture.rms[id]).abs() < 1e-8 * fixture.rms[id],
                "RMS {id}: {}",
                metrics.rms
            );
            assert!(
                (metrics.peak - fixture.peak[id]).abs() < 1e-8 * fixture.peak[id],
                "Peak {id}: {}",
                metrics.peak
            );
            if !metrics.accept(faces.len()) {
                let solution = &fixture.solved[rejected.len()];
                assert_eq!(solution.chart, id);
                solution.compare(&mut patch, &cancel)?;
                rejected.push(id);
            }
        }
        assert_eq!(rejected, [0, 8]);
        Ok(())
    })
}

#[test]
fn stop_after_one_parallel_round() -> Result<()> {
    CancellationToken::new().with_scope(|cancel| -> Result<()> {
        let mut groups = Pec::new(&torus()?, &cancel)?;
        let mut calls = 0;
        let result = groups.collapse(
            |_| {
                calls += 1;
                cancel.request_cancel("stop grouping");
            },
            &cancel,
        );
        let _ = result.expect_err("stopped before committing this group");
        assert_eq!(calls, 1);
        Ok(())
    })
}
