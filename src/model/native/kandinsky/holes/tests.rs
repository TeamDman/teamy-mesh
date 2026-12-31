use super::caps;
use super::caps::Cap;
use super::walk;
use eyre::Result;
use std::f64::consts::TAU;
use teamy_cancellation::CancellationScope;
use teamy_cancellation::CancellationToken;

fn select(points: &[[f64; 3]], cancel: &CancellationScope) -> Result<Option<Cap>> {
    caps::select(points, cancel, |_| Ok(true))
}

#[test]
fn splits_touching_cycles_independent_of_gpu_atomic_order() -> Result<()> {
    CancellationToken::new().with_scope(|cancel| -> Result<()> {
        let mut edges = [[0, 1], [1, 2], [2, 0], [0, 3], [3, 4], [4, 0]];
        let loops = walk::cycles(&edges, &cancel)?;
        assert_eq!(loops, vec![vec![0, 1, 2], vec![0, 3, 4]]);
        edges.reverse();
        assert_eq!(loops, walk::cycles(&edges, &cancel)?);
        Ok(())
    })
}

#[test]
fn odd_branches_leave_only_real_cycles() -> Result<()> {
    CancellationToken::new().with_scope(|scope| -> Result<()> {
        let branch = [[0, 1], [0, 2], [1, 2], [1, 3], [2, 4]];
        assert_eq!(walk::cycles(&branch, &scope)?, vec![vec![0, 1, 2]]);
        let branch = [[0, 1], [1, 2], [2, 3], [3, 1]];
        assert_eq!(walk::cycles(&branch, &scope)?, vec![vec![1, 2, 3]]);
        Ok(())
    })
}

#[test]
fn conflicting_winding_uses_incident_majority() -> Result<()> {
    CancellationToken::new().with_scope(|cancel| -> Result<()> {
        let edges = [[1, 0], [1, 2], [3, 2], [0, 3]];
        assert_eq!(walk::cycles(&edges, &cancel)?, vec![vec![0, 3, 2, 1]]);
        assert_eq!(walk::cycles(&[[0, 1], [1, 2]], &cancel)?.len(), 0);
        let _ = walk::cycles(&[[0, 1], [1, 0]], &cancel).expect_err("Duplicated boundary edge");
        Ok(())
    })
}

#[test]
fn projected_caps_preserve_the_opposite_outer_edge_winding() -> Result<()> {
    CancellationToken::new().with_scope(|cancel| -> Result<()> {
        let mut points = vec![
            [-0.6, -0.5, 0.],
            [0.6, -0.5, 0.],
            [0.6, 0.5, 0.],
            [0., 0.12, 0.],
            [-0.6, 0.5, 0.],
        ];
        for _ in 0..2 {
            let Some(Cap::Projected(faces)) = select(&points, &cancel)? else {
                eyre::bail!("Concave hole required a fallback");
            };
            assert_eq!(faces.len(), 3);
            for i in 0..5 {
                assert!(
                    faces.iter().any(
                        |face| (0..3).any(|a| face[a] == (i + 1) % 5 && face[(a + 1) % 3] == i)
                    )
                );
            }
            points.reverse();
        }
        Ok(())
    })
}

#[test]
fn fan_moves_a_quantized_center_off_a_crossing_and_rejects_a_line() -> Result<()> {
    CancellationToken::new().with_scope(|cancel| -> Result<()> {
        let invalid = [[0., 0., 0.], [1., 0., 0.], [0., f64::NAN, 0.]];
        assert!(select(&invalid, &cancel)?.is_none());
        let crossed = [[-1., -1., 0.], [1., 1., 0.], [-1., 1., 0.], [1., -1., 0.]];
        let Some(Cap::Fan(center)) = select(&crossed, &cancel)? else {
            eyre::bail!("Expected a fan for the bow tie");
        };
        assert!((center[0].abs() - center[1].abs()).abs() > 0.);
        assert!(select(&[[0., 0., 0.], [1., 0., 0.], [2., 0., 0.]], &cancel)?.is_none());
        Ok(())
    })
}

#[test]
fn large_cap_bounds_valence_and_observes_cancellation() -> Result<()> {
    CancellationToken::new().with_scope(|cancel| -> Result<()> {
        let points = (0..8200)
            .map(|index| {
                let angle = f64::from(index) * TAU / 8200.;
                [angle.cos(), angle.sin(), 0.]
            })
            .collect::<Vec<_>>();
        let Some(Cap::Balanced(faces)) = select(&points, &cancel)? else {
            eyre::bail!("Expected a balanced cap");
        };
        assert_eq!(faces.len(), 8198);
        let mut degree = vec![0_u32; points.len()];
        for &v in faces.as_flattened() {
            degree[v] += 1;
        }
        assert!(degree.into_iter().all(|n| n < 32));
        cancel.request_cancel("Synthetic cancellation");
        assert!(select(&points, &cancel).is_err());
        let _ =
            walk::cycles(&[[0, 1], [1, 2], [2, 0]], &cancel).expect_err("Cancelled boundary walk");
        Ok(())
    })
}
