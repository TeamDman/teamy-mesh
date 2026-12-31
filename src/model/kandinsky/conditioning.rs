use super::Flow;
use super::canvas::SIDE;
use eyre::Result;
use half::f16;
use std::array;
use teamy_cancellation::CancellationScope;

/// Native geometry conditioning up to the `DINOv3` feature extractor.
/// The encoder sees the full image, then the detail pass removes background
/// features. Coordinates use row, column order. Prefix tokens sit at zero.
#[derive(Debug)]
pub struct Conditioning {
    pub size: u16,
    pub luma: Vec<f32>,
    pub positions: Vec<[f32; 2]>,
    pub indices: Vec<usize>,
}

impl Conditioning {
    pub(super) fn prepare(
        pixels: &[[f16; 4]],
        flow: Flow,
        cancel: &CancellationScope,
    ) -> Result<Self> {
        cancel.bail_if_cancelled()?;
        let detail = flow == Flow::Detail;
        let size: u16 = if detail { 1024 } else { 768 };
        let extent = usize::from(size);
        let mut luma = Vec::with_capacity(extent * extent);
        let patches = size / 16;
        let stride = usize::from(patches);
        let mut keep = vec![!detail; stride * stride];
        let axis:Vec<_>=(0..size).map(|i| {
            let centre = (f32::from(i)+0.5)*(1024./f32::from(size))-0.5;
            #[expect(clippy::cast_possible_truncation,clippy::cast_sign_loss,reason="The 768-pixel pass samples [0, 1023) and the full 1024-pixel pass is direct")]
            let base=centre.floor() as usize;
            (base,centre.fract())
        }).collect();
        for y in 0..extent {
            cancel.bail_if_cancelled()?;
            for x in 0..extent {
                let [r, g, b, a] = if detail {
                    pixels[y * SIDE + x].map(f16::to_f32)
                } else {
                    let (i, fx) = axis[x];
                    let (j, fy) = axis[y];
                    let top = j * SIDE + i;
                    let bottom = top + SIDE;
                    // libtorch CPU bilinear vectorization contracts the upper
                    // left term with the already rounded upper right product.
                    array::from_fn(|c| {
                        let mut value = pixels[top + 1][c].to_f32() * (fx * (1. - fy));
                        value = pixels[top][c]
                            .to_f32()
                            .mul_add((1. - fx) * (1. - fy), value);
                        value = pixels[bottom][c].to_f32().mul_add((1. - fx) * fy, value);
                        pixels[bottom + 1][c].to_f32().mul_add(fx * fy, value)
                    })
                };
                luma.push(0.299 * r + 0.587 * g + 0.114 * b);
                if detail && a >= 1. / 255. {
                    keep[(y / 16) * stride + x / 16] = true;
                }
            }
        }
        let mut positions = vec![[0., 0.]; 5];
        let mut indices = Vec::from([0, 1, 2, 3, 4]);
        let center = |v: u16| (f32::from(v) + 0.5) / f32::from(patches) * 2. - 1.;
        for row in 0..patches {
            for col in 0..patches {
                let i = usize::from(row * patches + col);
                if keep[i] {
                    indices.push(i + 5);
                    positions.push([center(row), center(col)]);
                }
            }
        }
        Ok(Self {
            size,
            luma,
            positions,
            indices,
        })
    }
}
