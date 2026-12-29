//! Replay the weight-free CPU partition. The only algorithm input recorded
//! here is the list of jittered sites. Reference cells, adjacency, face
//! capacities, masks and min-cut decisions are not read by the solver.
use super::AssemblySession;
use super::cell_region::CellRegion;
use super::delaunay::Delaunay;
use super::surface::Surface;
use super::tetrahedral_costs::TetrahedralCosts;
use crate::file_io;
use eyre::Result;
use facet::Facet;
use teamy_cancellation::CancellationToken;

#[derive(Facet)]
struct Fixture {
    torch: String,
    device: String,
    observations: usize,
    sites: Vec<[u32; 3]>,
    cells: usize,
    shell: usize,
    solid: usize,
    free: usize,
    boundary: usize,
    cells_sha256: String,
    classified_sha256: String,
}

fn cube() -> Surface {
    let points = (0..8_u8)
        .map(|i| {
            [0, 1, 2].map(|k| {
                if i & (1u8 << k) == 0 {
                    -0.15625
                } else {
                    0.15625
                }
            })
        })
        .collect();
    let mut faces = Vec::new();
    for axis in 0..3 {
        let u = 1u32 << ((axis + 1) % 3);
        let v = 1u32 << ((axis + 2) % 3);
        for side in [0, 1 << axis] {
            faces.push([side, side + u, side + u + v]);
            faces.push([side, side + u + v, side + v]);
        }
    }
    Surface { points, faces }
}

#[test]
fn synthetic_partition_matches_recorded_cells_and_labels() -> Result<()> {
    let probe: Fixture = facet_json::from_str(include_str!("../../reference/partition.json"))?;
    assert_eq!(probe.device, "cpu");
    assert_eq!(probe.torch, "2.11.0+cu128");
    assert_eq!(probe.observations, 10);
    assert_eq!(probe.sites.len(), 108);
    CancellationToken::new().with_scope(|scope| -> Result<()> {
        let points: Vec<_> = probe
            .sites
            .iter()
            .map(|v| v.map(|word| f64::from(f32::from_bits(word))))
            .collect();
        let mesh = Delaunay::build(&points, None, &scope)?;
        let domain = mesh.domain();
        assert_eq!(domain.cells.len(), probe.cells);
        let source = cube();
        let index = AssemblySession::for_mesh(&source, |_| {}, &scope)?;
        let regions = domain.classify(&source, &index, 131. / 16_384., |_, _, _| {}, &scope)?;
        let solid = TetrahedralCosts::partition(domain, &regions, &scope)?;
        assert_eq!(
            regions.iter().filter(|&&v| v == CellRegion::Shell).count(),
            probe.shell
        );
        assert_eq!(
            regions.iter().filter(|&&v| v == CellRegion::Free).count(),
            probe.free
        );
        assert_eq!(solid.iter().filter(|&&v| v).count(), probe.solid);
        assert_eq!(domain.boundary(&solid, &scope)?.faces.len(), probe.boundary);
        let mut rows = Vec::new();
        for (i, &cell) in domain.cells.iter().enumerate() {
            let mut ids = cell;
            ids.sort_unstable();
            rows.push((
                ids,
                [
                    u32::from(regions[i] == CellRegion::Shell),
                    u32::from(domain.neighbors[i].contains(&0)),
                    u32::from(solid[i]),
                ],
            ));
        }
        rows.sort_unstable();
        let mut geometry = Vec::new();
        let mut classified = Vec::new();
        for (ids, labels) in rows {
            geometry.extend(ids.into_iter().flat_map(u32::to_le_bytes));
            classified.extend(ids.into_iter().chain(labels).flat_map(u32::to_le_bytes));
        }
        assert_eq!(file_io::digest(&geometry, &scope)?, probe.cells_sha256);
        assert_eq!(
            file_io::digest(&classified, &scope)?,
            probe.classified_sha256
        );
        Ok(())
    })
}
