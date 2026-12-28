//! Rasterize our studio mark directly into Cargo's private output directory.
//! The .ico holds 32-bit DIBs for common Windows scale factors.
use crate::mark::CORNERS;
use crate::mark::EDGES;
use std::env;
use std::fs;
use std::io;
use std::path::PathBuf;

const SIZES: [u16; 9] = [16, 20, 24, 32, 40, 48, 64, 128, 256];

fn ink(x: f32, y: f32, radius: f32) -> bool {
    EDGES.into_iter().any(|(start, end)| {
        let (ax, ay) = CORNERS[start];
        let (bx, by) = CORNERS[end];
        let dx = bx - ax;
        let dy = by - ay;
        let along = (((x - ax) * dx + (y - ay) * dy) / (dx * dx + dy * dy)).clamp(0., 1.);
        let u = x - (ax + along * dx);
        let v = y - (ay + along * dy);
        u * u + v * v < radius * radius
    })
}

fn raster(side: u16) -> Vec<u8> {
    let mut rgba = Vec::with_capacity(usize::from(side).pow(2) * 4);
    let pixel = 32. / f32::from(side);
    let radius = (pixel * 0.62).max(0.93);
    for row in 0..side {
        for col in 0..side {
            let mut covered = 0_u16;
            let mut strokes = 0_u16;
            for i in 0..4u16 {
                for j in 0..4u16 {
                    let coord =
                        |p: u16, s: u16| (f32::from(p) + (f32::from(s) + 0.5) / 4.) * pixel - 16.;
                    let x = coord(col, i);
                    let y = coord(row, j);
                    let u = (x.abs() - 9.5).max(0.);
                    let v = (y.abs() - 9.5).max(0.);
                    if u * u + v * v < 36. {
                        covered += 1;
                        strokes += u16::from(ink(x, y, radius));
                    }
                }
            }
            let channel = |dark: u16, light: u16| {
                ((dark * (covered - strokes) + light * strokes) / covered.max(1)).to_le_bytes()[0]
            };
            rgba.extend([
                channel(23, 103),
                channel(28, 224),
                channel(37, 191),
                ((covered * 255 + 8) / 16).to_le_bytes()[0],
            ]);
        }
    }
    rgba
}

// Rows in a positive-height DIB run from bottom to top. Its height includes
// the 1-bit transparency mask, whose scanlines are aligned to 32 bits.
fn bitmap(side: u16, rgba: &[u8]) -> Vec<u8> {
    let mut out = Vec::new();
    let width = usize::from(side);
    let header = [
        40_u32,
        u32::from(side),
        u32::from(side) * 2,
        1 | (32 << 16),
        0,
        0,
        0,
        0,
        0,
        0,
    ];
    out.extend(header.into_iter().flat_map(u32::to_le_bytes));
    let stride = width.div_ceil(32) * 4;
    let mut mask = vec![0u8; stride * width];
    for (y, row) in rgba.rchunks_exact(width * 4).enumerate() {
        for (x, p) in row.as_chunks::<4>().0.iter().enumerate() {
            out.extend([p[2], p[1], p[0], p[3]]);
            if p[3] == 0 {
                mask[y * stride + x / 8] |= 0x80 >> (x % 8);
            }
        }
    }
    out.extend(mask);
    out
}

pub fn generate() -> io::Result<()> {
    let path = PathBuf::from(
        env::var_os("OUT_DIR").ok_or_else(|| io::Error::other("Missing Cargo OUT_DIR"))?,
    );
    let mut table = vec![0, 0, 1, 0];
    let count = u16::try_from(SIZES.len()).map_err(io::Error::other)?;
    table.extend(count.to_le_bytes());
    let mut body = Vec::new();
    for side in SIZES {
        let color = raster(side);
        if side == 64 {
            fs::write(path.join("mesh.rgba"), &color)?;
        }
        let data = bitmap(side, &color);
        let offset = 6 + 16 * SIZES.len() + body.len();
        // ICO encodes a dimension of 256 with a zero.
        let n = side.to_le_bytes()[0];
        table.extend([n, n, 0, 0, 1, 0, 32, 0]);
        table.extend(
            u32::try_from(data.len())
                .map_err(io::Error::other)?
                .to_le_bytes(),
        );
        table.extend(
            u32::try_from(offset)
                .map_err(io::Error::other)?
                .to_le_bytes(),
        );
        body.extend(data);
    }
    table.extend(body);
    fs::write(path.join("mesh.ico"), table)
}
