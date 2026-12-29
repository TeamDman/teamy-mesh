use super::incidence::Incidence;
use super::midpoint_metrics::MidpointMetrics;
use super::midpoint_metrics::norm;
use super::midpoint_metrics::normal;
use super::surface::Surface;
use crate::asset::dot;
use crate::asset::sub;
use eyre::Result;
use eyre::ensure;
use teamy_cancellation::CancellationScope;

pub(super) struct MidpointMatch {
    pub(super) edge: [u32; 2],
    pub(super) position: [f32; 3],
    cost: f32,
}

fn quality([a, b, c]: [[f32; 3]; 3]) -> ([f32; 3], f32, f32) {
    let first = sub(b, a);
    let second = sub(c, a);
    let third = sub(c, b);
    let normal = normal(first, second);
    let squared = dot(first, first) + dot(second, second) + dot(third, third);
    (normal, norm(normal), squared)
}

impl MidpointMatch {
    /// Check every surviving face around both endpoints, retaining the link
    /// condition even when too few edges qualify to hit a requested budget.
    fn check(&mut self, mesh: &Surface, incidence: &Incidence) -> bool {
        let [a, b] = self.edge;
        let mut shared = 0;
        let mut left = [0_u32; 1024];
        let mut count = 0;
        let mut common = 0;
        let mut total = 0_u16;
        let mut penalty = 0_f32;
        for endpoint in self.edge {
            // Incidence stores face IDs in descending insertion order.
            for &id in incidence.incident(endpoint).iter().rev() {
                let face = mesh.faces[id as usize];
                for v in face {
                    if v == a || v == b {
                        continue;
                    }
                    if endpoint == a {
                        if !left[..count].contains(&v) {
                            left[count] = v;
                            count += 1;
                        }
                    } else if let Some(index) = left[..count].iter().position(|&x| x == v) {
                        left[index] = u32::MAX;
                        common += 1;
                    }
                }
                if face.contains(&a) && face.contains(&b) {
                    shared += usize::from(endpoint == a);
                    continue;
                }
                let old = face.map(|v| mesh.points[v as usize]);
                let new = face.map(|v| {
                    if v == a || v == b {
                        self.position
                    } else {
                        mesh.points[v as usize]
                    }
                });
                let (before, old_area, old_sum) = quality(old);
                let (after, new_area, new_sum) = quality(new);
                if old_area > 1e-6 * old_sum && new_area > 1e-6 * new_sum && dot(before, after) < 0.
                {
                    return false;
                }
                let shape = (2. * 3_f32.sqrt() * new_area) / new_sum.max(1e-20);
                penalty += 1. - shape.clamp(0., 1.);
                total += 1;
            }
        }
        if common > shared {
            return false;
        }
        let edge = sub(mesh.points[b as usize], mesh.points[a as usize]);
        self.cost += 0.001 * (penalty / f32::from(total.max(1))) * dot(edge, edge);
        true
    }

    fn key(&self) -> (u32, [u32; 2]) {
        (self.cost.to_bits(), self.edge)
    }

    pub(super) fn select(
        mesh: &Surface,
        diagonal2: f32,
        limit: usize,
        threshold: &mut f64,
        cancel: &CancellationScope,
    ) -> Result<(Vec<Self>, usize)> {
        let incidence = Incidence::build(mesh, cancel)?;
        let metric = MidpointMetrics::build(mesh, &incidence, cancel)?;
        let mut valid = Vec::new();
        valid.try_reserve_exact(metric.edges.len())?;
        let mut smallest = f32::INFINITY;
        for (i, &edge) in metric.edges.iter().enumerate() {
            if i.is_multiple_of(4096) {
                cancel.bail_if_cancelled()?;
            }
            if let Some((position, cost)) = metric.evaluate(mesh, edge, diagonal2) {
                smallest = smallest.min(cost);
                valid.push(Self {
                    edge,
                    position,
                    cost,
                });
            }
        }
        drop(metric);
        ensure!(smallest.is_finite(), "No eligible midpoint edges");
        while f64::from(smallest) > *threshold {
            *threshold *= 10.;
        }
        let mut best = vec![(u32::MAX, [u32::MAX; 2]); mesh.points.len()];
        let mut candidates = Vec::new();
        let mut all = true;
        for (i, mut entry) in valid.into_iter().enumerate() {
            if i.is_multiple_of(512) {
                cancel.bail_if_cancelled()?;
            }
            if f64::from(entry.cost) > *threshold {
                all = false;
                continue;
            }
            if !entry.check(mesh, &incidence) || f64::from(entry.cost) > *threshold {
                continue;
            }
            for endpoint in entry.edge {
                let key = &mut best[endpoint as usize];
                *key = (*key).min(entry.key());
            }
            candidates.push(entry);
        }
        ensure!(
            !all || !candidates.is_empty(),
            "No topology-preserving midpoint collapse remains"
        );
        let count = candidates.len();
        let mut selected = Vec::new();
        for (i, entry) in candidates.into_iter().enumerate() {
            if i.is_multiple_of(4096) {
                cancel.bail_if_cancelled()?;
            }
            if entry.edge.iter().all(|&v| entry.key() == best[v as usize]) {
                selected.push(entry);
            }
        }
        if selected.len() > limit {
            let _ = selected.select_nth_unstable_by_key(limit, Self::key);
            selected.truncate(limit);
            selected.sort_unstable_by_key(Self::key);
        }
        Ok((selected, count))
    }
}
