use super::Asset;
use super::Component;
use super::Inspection;
use super::MaterialSamples;
use super::add;
use super::cross;
use super::disjoint_set::DisjointSet;
use super::dot;
use super::sub;
use eyre::Result;
use eyre::ensure;
use std::cmp::Reverse;
use std::collections::HashMap;
use teamy_cancellation::CancellationScope;

fn vertices(
    asset: &Asset,
    report: &mut Inspection,
    cancel: &CancellationScope,
) -> Result<Vec<usize>> {
    let mut positions = HashMap::with_capacity(asset.positions.len());
    let mut weld = Vec::with_capacity(asset.positions.len());
    let mut low = [f32::INFINITY; 3];
    let mut high = [f32::NEG_INFINITY; 3];
    let mut uv_min = [f32::INFINITY; 2];
    let mut uv_max = [f32::NEG_INFINITY; 2];
    let mut lengths = Vec::with_capacity(asset.normals.len());
    for (i, vertex) in asset.positions.iter().enumerate() {
        if i.is_multiple_of(4096) {
            cancel.bail_if_cancelled()?;
        }
        let key = vertex.map(|x| if x == 0.0 { 0 } else { x.to_bits() });
        let next = positions.len();
        weld.push(*positions.entry(key).or_insert(next));
        for k in 0..3 {
            low[k] = low[k].min(vertex[k]);
            high[k] = high[k].max(vertex[k]);
        }
        for (k, v) in asset.uv[i].iter().copied().enumerate() {
            uv_min[k] = uv_min[k].min(v);
            uv_max[k] = uv_max[k].max(v);
        }
        let length = dot(asset.normals[i], asset.normals[i]).sqrt();
        ensure!(length.is_finite(), "Nonfinite normal length");
        lengths.push(length);
        report.non_unit_normals += usize::from(asset.has_material && (length - 1.).abs() > 0.01);
    }
    lengths.sort_unstable_by(f32::total_cmp);
    let n = lengths.len();
    ensure!(
        !asset.has_material || lengths[n / 2] + lengths[(n - 1) / 2] > 1.,
        "No usable normals"
    );
    ensure!(
        (0..3).all(|i| high[i] - low[i] > 1e-6 && high[i] <= 1e4 && low[i] >= -1e4),
        "Expected a bounded three-dimensional object"
    );
    ensure!(
        (0..2).all(|i| uv_min[i] >= -0.0001 && uv_max[i] <= 1.0001),
        "UVs outside a single atlas"
    );
    report.welded_vertices = positions.len();
    report.bounds = [low, high];
    report.uv_range = [uv_min, uv_max];
    Ok(weld)
}

#[expect(
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    clippy::cast_precision_loss,
    reason = "Atlas coordinates are clamped to the decoded PNG dimensions, at most 4096 per side"
)]
fn materials(
    asset: &Asset,
    mapped: &[[usize; 3]],
    cancel: &CancellationScope,
) -> Result<MaterialSamples> {
    ensure!(!mapped.is_empty(), "No mapped triangle with nonzero area");
    let (width, height) = asset.surface.dimensions();
    let mut ranges = [[255, 0]; 2];
    let mut count = 0;
    for face in mapped.iter().step_by(mapped.len().div_ceil(8192)) {
        if count % 512 == 0 {
            cancel.bail_if_cancelled()?;
        }
        let [a, b, c] = face.map(|i| asset.uv[i]);
        let texel =
            |i: usize, size: u32| (((a[i] + b[i] + c[i]) / 3.).clamp(0., 1.) * size as f32) as u32;
        let pixel = asset.surface.get_pixel(
            texel(0, width).min(width - 1),
            texel(1, height).min(height - 1),
        );
        for (channel, pair) in ranges.iter_mut().enumerate() {
            let value = pixel[1 + channel];
            pair[0] = pair[0].min(value);
            pair[1] = pair[1].max(value);
        }
        count += 1;
    }
    let range = |i: usize| {
        ranges[i].map(|b| (f64::from(b) * (asset.factors[i] / 255.) * 1e4).round_ties_even() / 1e4)
    };
    Ok(MaterialSamples {
        triangles: count,
        roughness: range(0),
        metallic: range(1),
    })
}

fn signed_volume(first: [f32; 3], second: [f32; 3], third: [f32; 3]) -> f64 {
    let [x, y, z] = first.map(f64::from);
    let [sx, sy, sz] = second.map(f64::from);
    let [tx, ty, tz] = third.map(f64::from);
    let [ux, uy, uz] = [sx - x, sy - y, sz - z];
    let [vx, vy, vz] = [tx - x, ty - y, tz - z];
    ((uy * vz - uz * vy) * x + (uz * vx - ux * vz) * y + (ux * vy - uy * vx) * z) / 6.
}

fn describe(asset: &Asset) -> Inspection {
    let mut report = Inspection {
        vertices: asset.positions.len(),
        triangles: asset.faces.len(),
        bytes: asset.bytes,
        double_sided: asset.double_sided,
        generator: asset.generator.clone(),
        material: "none".into(),
        ..Inspection::default()
    };
    if asset.has_material {
        let (width, height) = asset.base.dimensions();
        report.texture_size = [width, height];
        report.material = "metallic-roughness".into();
        report.embedded_maps = vec!["baseColor".into(), "metallicRoughness".into()];
    }
    report
}
/// The same f32 area test is applied when packing and when inspecting the exported GLB.
pub(crate) fn collapsed_uv([pa, pb, pc]: [[f32; 2]; 3]) -> bool {
    ((pb[0] - pa[0]) * (pc[1] - pa[1]) - (pb[1] - pa[1]) * (pc[0] - pa[0])).abs() <= 1e-12
}

pub(super) fn inspect(asset: &Asset, cancel: &CancellationScope) -> Result<Inspection> {
    let mut report = describe(asset);
    let weld = vertices(asset, &mut report, cancel)?;
    let [low, high] = report.bounds;
    let span = sub(high, low).into_iter().fold(0_f32, f32::max).min(1.);
    let threshold = 1e-12 * span * span;
    let mut components = DisjointSet::default();
    for _ in 0..report.welded_vertices {
        components.push();
    }
    let mut fans = DisjointSet::default();
    // Each undirected edge has one link node at each end, plus incidence and reverse counts.
    let mut edges: HashMap<(usize, usize), (usize, usize, usize)> = HashMap::new();
    let mut areas = Vec::new();
    let mut mapped = Vec::new();
    for (i, face) in asset.faces.iter().enumerate() {
        if i.is_multiple_of(2048) {
            cancel.bail_if_cancelled()?;
        }
        let [first, second, third] = face.map(|v| asset.positions[v]);
        let collapsed = collapsed_uv(face.map(|v| asset.uv[v]));
        let [na, nb, nc] = face.map(|v| asset.normals[v]);
        let normal = cross(sub(second, first), sub(third, first));
        if asset.has_material {
            report.opposed_normals += usize::from(dot(normal, add(add(na, nb), nc)) < 0.);
            report.zero_uv_triangles += usize::from(collapsed);
        }
        if dot(normal, normal).sqrt() <= threshold {
            report.degenerate_triangles += 1;
            continue;
        }
        if !collapsed {
            mapped.push(*face);
        }
        let verts = face.map(|v| weld[v]);
        areas.push((verts[0], signed_volume(first, second, third)));
        let mut outgoing = [0; 3];
        for k in 0..3 {
            let u = verts[k];
            let v = verts[(k + 1) % 3];
            components.join(u, v);
            let backwards = usize::from(u > v);
            let edge = edges.entry((u.min(v), u.max(v))).or_insert_with(|| {
                let link = fans.push();
                fans.push();
                (link, 0, 0)
            });
            edge.1 += 1;
            edge.2 += backwards;
            outgoing[k] = edge.0 + backwards;
        }
        for k in 0..3 {
            fans.join(outgoing[k], outgoing[(k + 2) % 3] ^ 1);
        }
    }
    let mut links = vec![0; report.welded_vertices];
    for (i, (&(u, v), &(end, count, backwards))) in edges.iter().enumerate() {
        if i.is_multiple_of(4096) {
            cancel.bail_if_cancelled()?;
        }
        report.boundary_edges += usize::from(count == 1);
        report.nonmanifold_edges += usize::from(count > 2);
        report.winding_conflicts += usize::from(count == 2 && backwards != 1);
        links[u] += usize::from(fans.root(end) == end);
        links[v] += usize::from(fans.root(end + 1) == end + 1);
    }
    report.split_fan_vertices = links.iter().filter(|&&n| n > 1).count();
    report.euler_characteristic = i64::try_from(links.iter().filter(|&&n| n > 0).count())?
        - i64::try_from(edges.len())?
        + i64::try_from(areas.len())?;
    let mut parts = vec![Component::default(); report.welded_vertices];
    for (i, (vertex, volume)) in areas.into_iter().enumerate() {
        if i.is_multiple_of(4096) {
            cancel.bail_if_cancelled()?;
        }
        let part = &mut parts[components.root(vertex)];
        part.triangles += 1;
        part.signed_volume += volume;
    }
    parts.retain(|p| p.triangles > 0);
    report.components = parts.len();
    report.negative_volume_components = parts.iter().filter(|p| p.signed_volume < -1e-8).count();
    parts.sort_by_key(|p| Reverse(p.triangles));
    parts.truncate(8);
    report.largest_components = parts;
    if asset.has_material {
        report.material_samples = materials(asset, &mapped, cancel)?;
    }
    report.flag();
    Ok(report)
}
