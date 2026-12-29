use super::surface::Surface;
use eyre::Result;
use eyre::ensure;
use std::array::from_fn;
use teamy_cancellation::CancellationScope;

/// Temporary data used only while partitioning the source mesh. Keeping
/// the split key and box together avoids following three vertex indices
/// on each comparison at every level of a multi-million-face hierarchy.
#[derive(Debug)]
pub(super) struct FaceBounds {
    pub(super) low: [f32; 3],
    pub(super) high: [f32; 3],
    pub(super) sum: [f32; 3],
    pub(super) id: u32,
}

impl FaceBounds {
    pub(super) fn prepare(mesh: &Surface, cancel: &CancellationScope) -> Result<Vec<Self>> {
        cancel.bail_if_cancelled()?;
        let mut faces = Vec::new();
        faces.try_reserve_exact(mesh.faces.len())?;
        for (i, face) in mesh.faces.iter().enumerate() {
            if i.is_multiple_of(8192) {
                cancel.bail_if_cancelled()?;
            }
            ensure!(
                face.iter().all(|&v| (v as usize) < mesh.points.len()),
                "Source face refers to a missing position"
            );
            let [a, b, c] = face.map(|v| mesh.points[v as usize]);
            ensure!(
                [a, b, c]
                    .into_iter()
                    .flatten()
                    .all(|x| x.is_finite() && x.abs() <= 1e4),
                "Invalid projection coordinate"
            );
            faces.push(Self {
                low: from_fn(|k| a[k].min(b[k]).min(c[k])),
                high: from_fn(|k| a[k].max(b[k]).max(c[k])),
                // Keep the original arithmetic, including the order of additions.
                sum: from_fn(|k| a[k] + b[k] + c[k]),
                id: u32::try_from(i)?,
            });
        }
        Ok(faces)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use teamy_cancellation::CancellationToken;

    #[test]
    fn bounds_and_keys_use_actual_vertices_and_reject_invalid_input() -> Result<()> {
        CancellationToken::new().with_scope(|scope| -> Result<()> {
            let mut mesh = Surface {
                points: vec![[0., -3., 1.], [2., -1., -2.], [-1., 2., 4.]],
                faces: vec![[0, 1, 2]],
            };
            let faces = FaceBounds::prepare(&mesh, &scope)?;
            assert_eq!(
                faces[0].low.map(f32::to_bits),
                [-1., -3., -2.].map(f32::to_bits)
            );
            assert_eq!(
                faces[0].high.map(f32::to_bits),
                [2., 2., 4.].map(f32::to_bits)
            );
            assert_eq!(
                faces[0].sum.map(f32::to_bits),
                [1., -2., 3.].map(f32::to_bits)
            );
            mesh.faces[0][1] = 4;
            let _ = FaceBounds::prepare(&mesh, &scope).expect_err("invalid source");
            mesh.faces[0][1] = 1;
            mesh.points[0][2] = f32::NAN;
            let _ = FaceBounds::prepare(&mesh, &scope).expect_err("invalid source");
            Ok(())
        })
    }
}
