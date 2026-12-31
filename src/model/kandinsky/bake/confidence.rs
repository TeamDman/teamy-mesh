use super::edges::canny;
use super::edges::grow;
use super::layers::near_edges;
use eyre::Result;
use eyre::ensure;
use teamy_cancellation::CancellationScope;

#[expect(
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    reason = "Both depth conversions map normalized values into 0 through 255"
)]
pub(super) fn compute(
    index: usize,
    depth: &[f32],
    cosine: &[f32],
    cancel: &CancellationScope,
) -> Result<Vec<f32>> {
    ensure!(
        depth.iter().all(|v| (0.0..=1.000_001).contains(v)),
        "Expected normalized camera depth"
    );
    let lo = depth.iter().copied().fold(f32::INFINITY, f32::min);
    let hi = depth.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let range = (hi - lo).max(1e-8);
    let background = grow(&depth.iter().map(|&d| d == 0.).collect::<Vec<_>>(), 4);
    let quantized: Vec<_> = depth.iter().map(|&v| (v * 255.) as u8).collect();
    let min = quantized.iter().copied().min().unwrap_or(0);
    let max = quantized.iter().copied().max().unwrap_or(0);
    let normalized: Vec<_> = quantized
        .iter()
        .map(|&v| {
            (f32::from(v - min) * 255. / f32::from((max - min).max(1))).round_ties_even() as u8
        })
        .collect();
    let sketch = canny(&normalized, cancel)?;
    let scaled: Vec<_> = depth
        .iter()
        .map(|&d| ((d - lo) / range * 255.) as u8)
        .collect();
    let edges = if scaled == normalized {
        sketch.clone()
    } else {
        canny(&scaled, cancel)?
    };
    let near = near_edges(depth, &background, &edges, cancel)?;
    let narrow = grow(&sketch, 1);
    let wide = grow(&sketch, 4);
    let threshold = if index < 4 { 55_f32 } else { 95_f32 }.to_radians().cos();
    Ok(cosine
        .iter()
        .enumerate()
        .map(|(i, &v)| {
            let reject = if near[i] { narrow[i] } else { wide[i] };
            if v >= threshold && !background[i] && !reject {
                v
            } else {
                0.
            }
        })
        .collect())
}
