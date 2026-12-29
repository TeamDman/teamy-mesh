//! Principal normal of a small, symmetric 3x3 covariance matrix.
use eyre::Result;
use eyre::ensure;
use std::array::from_fn;
use teamy_cancellation::CancellationScope;

fn dot(a: [f64; 3], b: [f64; 3]) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

fn smallest(mut m: [[f64; 3]; 3]) -> [f64; 3] {
    let mut vectors = [[1., 0., 0.], [0., 1., 0.], [0., 0., 1.]];
    for _ in 0..48 {
        let mut pair = [0, 1];
        for [i, j] in [[0, 2], [1, 2]] {
            if m[i][j].abs() > m[pair[0]][pair[1]].abs() {
                pair = [i, j];
            }
        }
        let [i, j] = pair;
        let off = m[i][j];
        if off.abs() <= f64::EPSILON * (m[i][i].abs() + m[j][j].abs()) {
            break;
        }
        let theta = 0.5 * (2. * off).atan2(m[j][j] - m[i][i]);
        let (sin, cos) = theta.sin_cos();
        let rotate = |a: f64, b: f64| [a * cos - b * sin, a * sin + b * cos];
        for row in &mut m {
            [row[i], row[j]] = rotate(row[i], row[j]);
        }
        for k in 0..3 {
            [m[i][k], m[j][k]] = rotate(m[i][k], m[j][k]);
            [vectors[i][k], vectors[j][k]] = rotate(vectors[i][k], vectors[j][k]);
        }
        m[i][j] = 0.;
        m[j][i] = 0.;
    }
    let index = (1..3).fold(0, |a, b| if m[b][b] < m[a][a] { b } else { a });
    let axis = vectors[index];
    let length = dot(axis, axis).sqrt();
    axis.map(|x| x / length)
}

pub(super) fn project(points: &[[f64; 3]], cancel: &CancellationScope) -> Result<Vec<[f64; 2]>> {
    ensure!(points.len() >= 3, "Expected at least three chart vertices");
    let mut center = [0.; 3];
    for (i, &p) in points.iter().enumerate() {
        if i.is_multiple_of(4096) {
            cancel.bail_if_cancelled()?;
        }
        for k in 0..3 {
            center[k] += p[k];
        }
    }
    let count = f64::from(u32::try_from(points.len())?);
    center = center.map(|e| e / count);
    let mut matrix = [[0.; 3]; 3];
    for (i, &point) in points.iter().enumerate() {
        if i.is_multiple_of(4096) {
            cancel.bail_if_cancelled()?;
        }
        let delta: [f64; 3] = from_fn(|k| point[k] - center[k]);
        for row in 0..3 {
            for col in 0..3 {
                matrix[row][col] += delta[row] * delta[col];
            }
        }
    }
    let n = smallest(matrix);
    let k = (1..3).fold(0, |a, b| if n[b].abs() < n[a].abs() { b } else { a });
    let mut tangent = n.map(|x| -x * n[k]);
    tangent[k] += 1.;
    let scale = dot(tangent, tangent).sqrt();
    tangent = tangent.map(|v| v / scale);
    let across = from_fn(|i| {
        let j = (i + 1) % 3;
        let h = (i + 2) % 3;
        n[j] * tangent[h] - n[h] * tangent[j]
    });
    let mut output = Vec::with_capacity(points.len());
    for (i, &p) in points.iter().enumerate() {
        if i.is_multiple_of(4096) {
            cancel.bail_if_cancelled()?;
        }
        output.push([dot(p, tangent), dot(p, across)]);
    }
    Ok(output)
}

#[cfg(test)]
mod tests {
    use super::*;
    use teamy_cancellation::CancellationToken;

    #[test]
    fn principal_projection_preserves_distances_on_a_tilted_plane() -> Result<()> {
        CancellationToken::new().with_scope(|cancel| -> Result<()> {
            let xyz = [[1., 2., 3.], [2., 3., 5.], [0., 3., 3.], [3., 4., 7.]];
            let uv = project(&xyz, &cancel)?;
            for i in 1..4 {
                let original: f64 = (0..3).map(|k| (xyz[i][k] - xyz[0][k]).powi(2)).sum();
                let flat: f64 = (0..2).map(|k| (uv[i][k] - uv[0][k]).powi(2)).sum();
                assert!((original - flat).abs() < 1e-12);
            }
            Ok(())
        })
    }
}
