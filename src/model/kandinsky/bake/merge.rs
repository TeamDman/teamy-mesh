use super::CameraReport;
use super::Color;
use super::SIZE;
use super::edges::neighbors;
use super::passes::Passes;
use super::raster::Raster;
use crate::sdk::EtaBasis;
use crate::sdk::Progress;
use eyre::Result;
use eyre::ensure;
use std::time::Instant;
use teamy_cancellation::CancellationScope;

#[derive(Clone, Copy)]
struct Sample {
    color: Color,
    strength: f32,
    pixel: usize,
}
fn strength(confidence: f32) -> f32 {
    let x = confidence.powi(4);
    let a = x.powi(5);
    a / (a + (1. - x).powi(5))
}

pub(super) struct Merge {
    pub(super) cameras: Vec<CameraReport>,
    pub(super) color: Vec<Color>,
    pub(super) observed: Vec<bool>,
    pub(super) conflicts: usize,
    pub(super) owners: usize,
}

impl Merge {
    pub(super) fn combine(
        raster: &Raster,
        passes: &Passes,
        notify: &mut impl FnMut(&Progress),
        cancel: &CancellationScope,
    ) -> Result<Self> {
        let count = SIZE * SIZE;
        let mut out = Self {
            cameras: Vec::new(),
            color: vec![[0.; 5]; count],
            observed: vec![false; count],
            conflicts: 0,
            owners: 0,
        };
        let mut trust = vec![0_f32; count];
        let mut by_view = Vec::with_capacity(6);
        let started = Instant::now();
        let mut progress = Progress {
            phase: "Kandinsky3D inverse projection".into(),
            eta_basis: EtaBasis::Items,
            items_total: Some(6),
            ..Progress::default()
        };
        notify(&progress);
        let mut available = 12_000_000_usize;
        for camera in 0..6 {
            let mut view = passes.projection(camera, cancel)?;
            let mut samples = Vec::new();
            let mut present = 0_u32;
            let mut shared = 0_u32;
            for (pixel, &p) in raster.positions.iter().enumerate() {
                if pixel.is_multiple_of(4096) {
                    cancel.bail_if_cancelled()?;
                }
                if raster.faces[pixel] < 0 {
                    continue;
                }
                if let Some((color, confidence)) = view.sample(p) {
                    if confidence.powi(4) > 0. {
                        present += 1;
                        shared += u32::from(trust[pixel] > 0.);
                    }
                    ensure!(available > 0, "Excessive texture sample count");
                    available -= 1;
                    samples.push(Sample {
                        color,
                        pixel,
                        strength: strength(confidence),
                    });
                }
            }
            view.report.skipped = present > 0 && shared * 100 > 99 * present;
            for (i, s) in samples.iter_mut().enumerate() {
                if i.is_multiple_of(8192) {
                    cancel.bail_if_cancelled()?;
                }
                if view.report.skipped {
                    s.strength = 0.;
                }
                for (value, c) in out.color[s.pixel].iter_mut().zip(s.color) {
                    *value += c * s.strength;
                }
                trust[s.pixel] += s.strength;
            }
            by_view.push(samples);
            out.cameras.push(view.report);
            progress.items_done += 1;
            progress.measure(started.elapsed());
            notify(&progress);
        }
        for (i, t) in trust.into_iter().enumerate() {
            if i.is_multiple_of(8192) {
                cancel.bail_if_cancelled()?;
            }
            out.observed[i] = t > 1e-8;
            out.color[i] = out.color[i].map(|c| c / t.max(1e-8));
        }
        ensure!(
            out.observed.contains(&true),
            "None of the six cameras observed the atlas"
        );
        out.assign(&by_view, cancel)?;
        Ok(out)
    }

    fn assign(&mut self, views: &[Vec<Sample>], cancel: &CancellationScope) -> Result<()> {
        let mut conflict = vec![false; SIZE * SIZE];
        // Sorted sparse samples keep assignment proportional to view coverage.
        for (index, left) in views.iter().enumerate() {
            for right in &views[index + 1..] {
                let mut cursor = 0;
                for (i, a) in left.iter().enumerate() {
                    if i.is_multiple_of(8192) {
                        cancel.bail_if_cancelled()?;
                    }
                    while cursor < right.len() && right[cursor].pixel < a.pixel {
                        cursor += 1;
                    }
                    let Some(b) = right.get(cursor) else { break };
                    if b.pixel != a.pixel || !self.observed[a.pixel] {
                        continue;
                    }
                    let dist = (0..3)
                        .map(|k| (a.color[k] - b.color[k]).powi(2))
                        .sum::<f32>();
                    if dist >= 0.0625 {
                        conflict[a.pixel] = true;
                    }
                }
            }
        }
        let mut labels = vec![0_u32; SIZE * SIZE];
        let mut queue = Vec::new();
        for i in 0..conflict.len() {
            if i.is_multiple_of(8192) {
                cancel.bail_if_cancelled()?;
            }
            if !conflict[i] || labels[i] != 0 {
                continue;
            }
            self.owners += 1;
            let label = u32::try_from(self.owners)?;
            labels[i] = label;
            queue.push(i);
            while let Some(p) = queue.pop() {
                self.conflicts += 1;
                if self.conflicts.is_multiple_of(8192) {
                    cancel.bail_if_cancelled()?;
                }
                for n in neighbors(p, SIZE, 1) {
                    if conflict[n] && labels[n] == 0 {
                        labels[n] = label;
                        queue.push(n);
                    }
                }
            }
        }
        let mut scores = vec![[0_f64; 6]; self.owners + 1];
        for (index, samples) in views.iter().enumerate() {
            for (i, s) in samples.iter().enumerate() {
                if i.is_multiple_of(8192) {
                    cancel.bail_if_cancelled()?;
                }
                scores[labels[s.pixel] as usize][index] +=
                    f64::from(s.strength) * if index < 4 { 1. } else { 0.5 };
            }
        }
        let best: Vec<_> = scores
            .iter()
            .map(|weights| (1..6).fold(0, |a, b| if weights[b] > weights[a] { b } else { a }))
            .collect();
        for (index, samples) in views.iter().enumerate() {
            for (i, s) in samples.iter().enumerate() {
                if i.is_multiple_of(8192) {
                    cancel.bail_if_cancelled()?;
                }
                let id = labels[s.pixel] as usize;
                if id > 0 && index == best[id] {
                    self.color[s.pixel] = s.color;
                }
            }
        }
        Ok(())
    }
}
