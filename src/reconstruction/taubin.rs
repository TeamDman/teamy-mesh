use super::ring::Ring;
use super::surface::Surface;
use eyre::Result;
use std::mem;
use teamy_cancellation::CancellationScope;

impl Surface {
    pub(super) fn taubin(
        &mut self,
        pairs: usize,
        mut progress: impl FnMut(usize),
        cancel: &CancellationScope,
    ) -> Result<()> {
        let ring = Ring::new(self, cancel)?;
        let mut next = vec![[0.; 3]; self.points.len()];
        for i in 0..pairs {
            for weight in [0.5, -0.53] {
                ring.pass(&self.points, &mut next, weight, cancel)?;
                mem::swap(&mut self.points, &mut next);
            }
            progress(i + 1);
            cancel.bail_if_cancelled()?;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use teamy_cancellation::CancellationToken;

    fn sample() -> Surface {
        Surface {
            points: vec![
                [0., 0., 0.],
                [2., 0., 0.],
                [0., 2., 0.],
                [2., 2., 0.],
                [3.; 3],
            ],
            faces: vec![[0, 1, 2], [2, 1, 3]],
        }
    }

    #[test]
    fn shared_edge_is_weighted_once_and_isolated_point_is_fixed() -> Result<()> {
        CancellationToken::new().with_scope(|scope| -> Result<()> {
            let mut mesh = sample();
            let ring = Ring::new(&mesh, &scope)?;
            assert_eq!(&ring.adjacent[ring.offsets[1]..ring.offsets[2]], &[2, 3, 0]);
            let mut next = vec![[0.; 3]; 5];
            ring.pass(&mesh.points, &mut next, 0.5, &scope)?;
            assert_eq!(next[0].map(f32::to_bits), [0.5, 0.5, 0.].map(f32::to_bits));
            let mut complete = 0;
            mesh.taubin(20, |n| complete = n, &scope)?;
            assert_eq!(complete, 20);
            assert_eq!(mesh.points[4].map(f32::to_bits), [3.; 3].map(f32::to_bits));
            Ok(())
        })
    }

    #[test]
    fn cancellation_stops_before_the_next_pair() -> Result<()> {
        CancellationToken::new().with_scope(|scope| -> Result<()> {
            let mut mesh = sample();
            let mut complete = 0;
            let result = mesh.taubin(
                20,
                |n| {
                    complete = n;
                    if n == 2 {
                        scope.request_cancel("Stop smoothing");
                    }
                },
                &scope,
            );
            let _ = result.expect_err("requested cancellation");
            assert_eq!(complete, 2);
            Ok(())
        })
    }
}
