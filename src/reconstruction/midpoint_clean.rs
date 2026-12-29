use super::corner_groups::CornerGroups;
use super::midpoint_metrics::norm;
use super::midpoint_metrics::normal;
use super::surface::Surface;
use crate::asset::add;
use crate::asset::sub;
use eyre::Result;
use eyre::ensure;
use std::collections::BTreeMap;
use teamy_cancellation::CancellationScope;

fn area2([a, b, c]: [[f32; 3]; 3]) -> f32 {
    norm(normal(sub(b, a), sub(c, a)))
}

/// Recreate grid welding before reduction. The sorted cell order only
/// replaces the original IDs when at least one cell has repeated points.
fn weld(surface: &mut Surface, cancel: &CancellationScope) -> Result<()> {
    let [low, high] = surface.bounds(cancel)?;
    let step = norm(sub(high, low)) * 1e-5;
    ensure!(step.is_normal(), "Midpoint input has zero extent");
    let scale = step.recip();
    let cell = |p| sub(p, low).map(|v| (v * scale).round_ties_even().max(0.).to_bits());
    let mut groups = BTreeMap::new();
    for (i, &point) in surface.points.iter().enumerate() {
        if i.is_multiple_of(4096) {
            cancel.bail_if_cancelled()?;
        }
        let (sum, count, _) = groups.entry(cell(point)).or_insert(([0.; 3], 0_f32, 0_u32));
        *sum = add(*sum, point);
        *count += 1.;
    }
    if groups.len() == surface.points.len() {
        return Ok(());
    }
    let mut points = Vec::with_capacity(groups.len());
    for (i, (sum, n, id)) in groups.values_mut().enumerate() {
        if i.is_multiple_of(4096) {
            cancel.bail_if_cancelled()?;
        }
        *id = u32::try_from(i)?;
        points.push(sum.map(|x| x / *n));
    }
    for (i, face) in surface.faces.iter_mut().enumerate() {
        if i.is_multiple_of(4096) {
            cancel.bail_if_cancelled()?;
        }
        *face = face.map(|v| groups[&cell(surface.points[v as usize])].2);
    }
    surface.points = points;
    Ok(())
}

fn sliver([a, b, c]: [[f32; 3]; 3]) -> Option<usize> {
    let lengths = [sub(b, a), sub(c, b), sub(a, c)].map(norm);
    let mut smallest = 0;
    for k in 1..3 {
        if lengths[k] < lengths[smallest] {
            smallest = k;
        }
    }
    let next = lengths[(smallest + 1) % 3];
    let last = lengths[(smallest + 2) % 3];
    let longest = next.max(last);
    let aspect = longest * longest / (area2([a, b, c]) + 1e-12);
    let short = lengths[smallest];
    let cosine = (next * next + last * last - short * short) / (2. * next * last + 1e-12);
    (aspect > 100. || cosine > 0.5_f32.to_radians().cos()).then_some(smallest)
}

fn compact(surface: &mut Surface, minimum: usize, cancel: &CancellationScope) -> Result<()> {
    let mut groups = CornerGroups::new(surface.points.len())?;
    for (i, &[a, b, c]) in surface.faces.iter().enumerate() {
        if i.is_multiple_of(4096) {
            cancel.bail_if_cancelled()?;
        }
        groups.join(a, b);
        groups.join(b, c);
    }
    let mut sizes = vec![0_usize; surface.points.len()];
    let mut keep_all = true;
    for (i, face) in surface.faces.iter().enumerate() {
        if i.is_multiple_of(4096) {
            cancel.bail_if_cancelled()?;
        }
        let n = &mut sizes[groups.root(face[0]) as usize];
        *n += 1;
        if *n >= minimum {
            keep_all = false;
        }
    }
    let mut ids = vec![u32::MAX; surface.points.len()];
    let mut kept = 0;
    for (i, face) in surface.faces.iter_mut().enumerate() {
        if i.is_multiple_of(4096) {
            cancel.bail_if_cancelled()?;
        }
        if keep_all || sizes[groups.root(face[0]) as usize] >= minimum {
            for &v in face.iter() {
                ids[v as usize] = 0;
            }
            kept += 1;
        } else {
            *face = [u32::MAX; 3];
        }
    }
    let mut next = 0;
    for (i, id) in ids.iter_mut().enumerate() {
        if i.is_multiple_of(4096) {
            cancel.bail_if_cancelled()?;
        }
        if *id == 0 {
            surface.points[next] = surface.points[i];
            *id = u32::try_from(next)?;
            next += 1;
        }
    }
    surface.points.truncate(next);
    let mut out = 0;
    for i in 0..surface.faces.len() {
        if i.is_multiple_of(4096) {
            cancel.bail_if_cancelled()?;
        }
        let face = surface.faces[i];
        if face[0] != u32::MAX {
            surface.faces[out] = face.map(|v| ids[v as usize]);
            out += 1;
        }
    }
    ensure!(out == kept && kept > 0, "Empty midpoint result");
    surface.faces.truncate(out);
    Ok(())
}

impl Surface {
    /// Keep the first occurrence of each vertex set. A duplicate switches
    /// the output to lexicographic group order, as in the reference.
    pub(super) fn midpoint_unique(&mut self, cancel: &CancellationScope) -> Result<()> {
        let mut first = BTreeMap::new();
        for (i, &face) in self.faces.iter().enumerate() {
            if i.is_multiple_of(4096) {
                cancel.bail_if_cancelled()?;
            }
            let mut key = face;
            key.sort_unstable();
            first.entry(key).or_insert(face);
        }
        if first.len() != self.faces.len() {
            self.faces = first.into_values().collect();
        }
        Ok(())
    }

    pub(super) fn midpoint_prepare(&mut self, cancel: &CancellationScope) -> Result<()> {
        weld(self, cancel)?;
        let mut next = 0;
        for i in 0..self.faces.len() {
            if i.is_multiple_of(4096) {
                cancel.bail_if_cancelled()?;
            }
            let face = self.faces[i];
            if area2(face.map(|v| self.points[v as usize])) >= 2e-14 {
                self.faces[next] = face;
                next += 1;
            }
        }
        self.faces.truncate(next);
        self.midpoint_unique(cancel)?;
        compact(self, 1, cancel)
    }

    pub(super) fn midpoint_finish(&mut self, cancel: &CancellationScope) -> Result<()> {
        self.midpoint_unique(cancel)?;
        self.separate_sheets(cancel)?;
        let mut labels = CornerGroups::new(self.points.len())?;
        let mut next = 0;
        for i in 0..self.faces.len() {
            if i.is_multiple_of(4096) {
                cancel.bail_if_cancelled()?;
            }
            let face = self.faces[i];
            let points = face.map(|v| self.points[v as usize]);
            if area2(points) < 2e-14 {
                continue;
            }
            if let Some(k) = sliver(points) {
                labels.join(face[k], face[(k + 1) % 3]);
            }
            self.faces[next] = face;
            next += 1;
        }
        self.faces.truncate(next);
        next = 0;
        for i in 0..self.faces.len() {
            if i.is_multiple_of(4096) {
                cancel.bail_if_cancelled()?;
            }
            let [a, b, c] = self.faces[i].map(|v| labels.root(v));
            if a != b && b != c && c != a {
                self.faces[next] = [a, b, c];
                next += 1;
            }
        }
        self.faces.truncate(next);
        compact(self, 8, cancel)
    }
}
