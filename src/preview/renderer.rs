//! CPU rasterization keeps orbit, still renders and headless capture on the same path.
//! The inspection projection and three-light GGX approximation follow the Teamy Docs
//! TRELLIS preview. No offscreen GPU context or filesystem access is needed here.
use super::Camera;
use crate::asset::Asset;
use crate::asset::cross;
use crate::asset::dot;
use crate::asset::normalize;
use crate::asset::scale;
use crate::asset::sub;
use eyre::Result;
use eyre::ensure;
use image::Rgba;
use image::RgbaImage;
use std::array::from_fn;
use teamy_cancellation::CancellationScope;

type Coordinates = Vec<[f32; 3]>;
#[expect(
    clippy::cast_precision_loss,
    reason = "The validated viewport has at most 8192 pixels per side"
)]
fn project(
    asset: &Asset,
    cam: Camera,
    [width, height]: [u32; 2],
    cancel: &CancellationScope,
) -> Result<(Coordinates, Coordinates)> {
    let (sin_yaw, cos_yaw) = cam.yaw.to_radians().sin_cos();
    let (sin_pitch, cos_pitch) = cam.pitch.to_radians().sin_cos();
    let eye = [sin_yaw * cos_pitch, sin_pitch, cos_yaw * cos_pitch];
    let right = [cos_yaw, 0., -sin_yaw];
    let down = cross(right, eye);
    let rotate = |projected: [f32; 3]| {
        [
            dot(projected, right),
            dot(projected, down),
            dot(projected, eye),
        ]
    };
    let mut projected = Vec::with_capacity(asset.positions.len());
    let mut normals = Vec::with_capacity(asset.normals.len());
    let mut lo = [f32::INFINITY; 3];
    let mut hi = [f32::NEG_INFINITY; 3];
    for (i, vertex) in asset.positions.iter().enumerate() {
        if i.is_multiple_of(4096) {
            cancel.bail_if_cancelled()?;
        }
        let rotated = rotate(*vertex);
        for axis in 0..3 {
            lo[axis] = lo[axis].min(rotated[axis]);
            hi[axis] = hi[axis].max(rotated[axis]);
        }
        projected.push(rotated);
        normals.push(rotate(asset.normals[i]));
    }
    let size = width.min(height) as f32;
    let span = (hi[0] - lo[0]).max(hi[1] - lo[1]);
    ensure!(span > 0. && span.is_finite(), "Cannot frame this mesh");
    let factor = size * 0.86 / span * cam.zoom;
    for point in &mut projected {
        point[0] = (point[0] - f32::midpoint(hi[0], lo[0])) * factor
            + width as f32 * 0.5
            + cam.pan_x * size;
        point[1] = (point[1] - f32::midpoint(hi[1], lo[1])) * factor
            + height as f32 * 0.5
            + cam.pan_y * size;
        point[2] -= f32::midpoint(hi[2], lo[2]);
    }

    Ok((projected, normals))
}

/// Render a transparent orthographic view using the embedded atlas.
///
/// # Errors
/// Invalid dimensions, camera, excessive overdraw or a cancelled request.
#[expect(
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    clippy::cast_precision_loss,
    reason = "Bounded pixel and atlas coordinates fit the output dimensions and float mantissa"
)]
pub fn render(
    asset: &Asset,
    camera: Camera,
    [width, height]: [u32; 2],
    cancel: &CancellationScope,
) -> Result<RgbaImage> {
    cancel.bail_if_cancelled()?;
    let cam = camera.validate()?;
    ensure!(
        (1..=8192).contains(&width) && (1..=8192).contains(&height),
        "Render size must be 1 to 8192 pixels per side"
    );
    let samples = cam.samples.scale();
    let [width, height] = [width * samples, height * samples];
    ensure!(
        width <= 8192 && height <= 8192,
        "Four-sample views are limited to 4096 pixels per side"
    );
    let (projected, normals) = project(asset, cam, [width, height], cancel)?;
    let mut depth = vec![f32::NEG_INFINITY; (width * height) as usize];
    let mut frame = RgbaImage::new(width, height);
    let mut work = 0_u64;
    for (triangle, &[ia, ib, ic]) in asset.faces.iter().enumerate() {
        if triangle.is_multiple_of(128) {
            cancel.bail_if_cancelled()?;
        }
        let (first, second, third) = (projected[ia], projected[ib], projected[ic]);
        let [second_x, second_y, _] = sub(second, first);
        let [third_x, third_y, _] = sub(third, first);
        let det = second_x * third_y - second_y * third_x;
        if det.abs() <= 1e-7 || (!asset.double_sided && det >= 0.) {
            continue;
        }
        let range = |axis: usize, end: u32| {
            let start = (first[axis].min(second[axis]).min(third[axis]) - 0.5).ceil() as u32;
            let stop = (first[axis].max(second[axis]).max(third[axis]) + 0.5).floor() as u32;
            start.min(end)..stop.min(end)
        };
        let xs = range(0, width);
        let ys = range(1, height);
        work += xs.len() as u64 * ys.len() as u64;
        ensure!(
            work <= 256_000_000,
            "Excessive inspection overdraw, reduce zoom or render dimensions"
        );
        let [na, nb, nc] = [normals[ia], normals[ib], normals[ic]];
        let [ta, tb, tc] = [asset.uv[ia], asset.uv[ib], asset.uv[ic]];
        let edges = [
            (second_x - third_x).hypot(second_y - third_y),
            third_x.hypot(third_y),
            second_x.hypot(second_y),
        ]
        .map(|len| (det.abs() / len.max(1e-7)) / samples as f32);
        for y in ys {
            if y % 128 == 0 {
                cancel.bail_if_cancelled()?;
            }
            let dy = y as f32 + 0.5 - first[1];
            for x in xs.clone() {
                let dx = x as f32 + 0.5 - first[0];
                let beta = (dx * third_y - dy * third_x) / det;
                let gamma = (dy * second_x - dx * second_y) / det;
                let alpha = 1. - beta - gamma;
                if alpha.min(beta).min(gamma) < -1e-5 {
                    continue;
                }
                let blend =
                    |x: f32, y: f32, depth_value: f32| alpha * x + beta * y + gamma * depth_value;
                let depth_value = blend(first[2], second[2], third[2]);
                let index = (y * width + x) as usize;
                if depth_value < depth[index] {
                    continue;
                }
                depth[index] = depth_value;
                let uv = from_fn(|axis| blend(ta[axis], tb[axis], tc[axis]));
                let (base, surface) = cam.texture_filter.sample(&asset.base, &asset.surface, uv);
                let normal = normalize(from_fn(|axis| blend(na[axis], nb[axis], nc[axis])));
                let normal = if det > 0. { scale(normal, -1.) } else { normal };
                let distance = (alpha * edges[0])
                    .min(beta * edges[1])
                    .min(gamma * edges[2]);
                let [red, green, blue] =
                    cam.shading
                        .shade(base, surface, normal, asset.factors, distance);
                frame.put_pixel(x, y, Rgba([red, green, blue, 255]));
            }
        }
    }
    drop(depth);
    cam.samples.resolve(frame, cancel)
}
