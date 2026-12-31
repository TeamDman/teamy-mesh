//! Stage timing is part of the selected revision. All data comes from the
//! saved job status. A chart never loads weights or queries a live device.
use super::command::Command;
use super::frame::Frame;
use super::job_progress::elapsed;
use super::theme::CARD;
use super::theme::LINE;
use super::theme::MINT;
use super::theme::MUTED;
use super::theme::PANEL;
use super::theme::TEXT;
use super::theme::WARN;
use super::theme::count;
use super::theme::label;
use super::theme::muted;
use super::views::area;
use crate::sdk::AttentionLayout;
use crate::sdk::Backend;
use crate::sdk::GpuStageMemory;
use crate::sdk::JobSnapshot;
use crate::sdk::Progress;
use crate::studio::Action;
use crate::studio::Page;
use eframe::egui::Align2;
use eframe::egui::FontId;
use eframe::egui::Rect;
use eframe::egui::RichText;
use eframe::egui::ScrollArea;
use eframe::egui::Sense;
use eframe::egui::Ui;
use eframe::egui::Vec2;
use eframe::egui::pos2;
use std::time::Duration;

struct Stage<'a> {
    title: &'a str,
    seconds: f64,
    device: Option<&'a GpuStageMemory>,
    order: u8,
    restored: bool,
}

impl<'a> Stage<'a> {
    fn new(name: &'a str, seconds: f64, measurements: &'a [GpuStageMemory]) -> Self {
        // Native durations surround guarded CUDA passes and their
        // host work. Reference stages use names reported by the container.
        let (order, title, device_key) = match name {
            "preprocess" => (0, "Prepare image", name),
            "image encoding" => (1, "Image encoding", "Dino"),
            "conditioning" => (1, "Image encoding", name),
            "structure sampling" => (2, "Structure", "Structure"),
            "structure" => (2, "Structure", name),
            "structure decoding" => (3, "Structure decode", "DecodeStructure"),
            "coarse shape sampling" => (4, "Shape 512", "Shape512"),
            "shape_512" => (4, "Shape 512", name),
            "cascade upsampling" => (5, "Upsampling", "DecodeCascade"),
            "fine shape sampling" => (6, "Shape 1024", "Shape1024"),
            "shape_1024" => (6, "Shape 1024", name),
            "surface decoding" => (7, "Surface decode", "DecodeSurface"),
            "decode_shape" => (7, "Surface decode", name),
            "texture sampling" => (8, "Texture", "Texture"),
            "texture" => (8, "Texture", name),
            "material decoding" => (9, "Material decode", "DecodeTexture"),
            "decode_texture" => (9, "Material decode", name),
            "native GLB export" | "export" => (10, "GLB export", name),
            _ => (11, name, name),
        };
        Self {
            title,
            seconds,
            device: measurements.iter().find(|row| row.stage == device_key),
            order,
            restored: false,
        }
    }

    fn kandinsky(name: &'a str, seconds: f64, measurements: &'a [GpuStageMemory]) -> Self {
        let prior = name.strip_prefix("restored ");
        let key = prior.unwrap_or(name);
        let (order, title, device_key) = match key {
            "retained-geometry" => (6, "Saved shape", ""),
            "image" => (0, "Image encoding", "Kandinsky3D ViT-H+"),
            "coarse-flow" => (1, "Coarse flow", "Kandinsky3D coarse flow"),
            "coarse-surface" => (2, "Coarse surface", "Kandinsky3D coarse decoder"),
            "anchors" => (3, "Anchors", "Kandinsky3D anchor lattice"),
            "detail-flow" => (4, "Detail flow", "Kandinsky3D detail flow"),
            "detail-surface" => (5, "Detail surface", "Kandinsky3D detail decoder"),
            "reduction" => (6, "Simplification", "Kandinsky3D reduction and orientation"),
            "texture-layout" => (7, "UV layout", ""),
            "texture-views" => (8, "Six views", ""),
            "texture-encode" => (9, "View encoding", "Kandinsky3D texture encode"),
            "texture-flow" => (10, "Texture flow", "Kandinsky3D texture diffusion"),
            "texture-decode" => (11, "Map decoding", "Kandinsky3D texture decode"),
            "texture-bake" => (12, "Bake maps", ""),
            _ => (13, key, key),
        };
        let restored = prior.is_some();
        let device = measurements
            .iter()
            .find(|row| !restored && row.stage == device_key);
        Self {
            title,
            seconds,
            device,
            order,
            restored,
        }
    }
}

fn duration(seconds: f64) -> String {
    if seconds > 0. && seconds < 0.001 {
        "<1 ms".to_owned()
    } else if seconds < 1. {
        format!("{:.0} ms", seconds * 1_000.)
    } else if seconds < 60. {
        format!("{seconds:.2} s")
    } else if let Ok(span) = Duration::try_from_secs_f64(seconds.round()) {
        format!("{}m {:02}s", span.as_secs() / 60, span.as_secs() % 60)
    } else {
        "—".to_owned()
    }
}

fn sample_summary(ui: &mut Ui, devices: &[GpuStageMemory]) {
    let boards = devices.iter().filter_map(|d| d.board.as_ref());
    if let Some(free) = boards.clone().map(|b| b.minimum_uncommitted_mib).min() {
        let readings = boards.fold(0_u64, |total, b| total.saturating_add(b.samples));
        ui.label(muted(format!(
            "At least {} MiB free after reservations across {readings} GPU readings",
            count(free)
        )));
    }
}

#[expect(
    clippy::cast_possible_truncation,
    reason = "Time ratios are bounded to [0, 1] before plotting in logical pixels"
)]
fn chart(ui: &mut Ui, rows: &[Stage<'_>]) {
    let longest = rows.iter().map(|r| r.seconds).fold(0.0_f64, f64::max);
    let device = rows.iter().any(|r| r.device.is_some() || r.restored);
    let width = ui.available_width();
    let compact = width < 595.;
    let row_height = if compact { 25. } else { 29. };
    let name_width = if !device {
        (width - 90.).clamp(118., 262.)
    } else if compact {
        118.
    } else {
        153.
    };
    let x_time = width - if device { 98. } else { 8. };
    let bar_width = (x_time - name_width - 80.).max(0.);
    let metric = |ui: &Ui, r: Rect, x: f32, text: &str, tint| {
        label(
            ui,
            pos2(r.left() + x, r.center().y),
            Align2::RIGHT_CENTER,
            text,
            12.,
            tint,
        );
    };
    let (head, _) = ui.allocate_exact_size(Vec2::new(width, 18.), Sense::hover());
    label(
        ui,
        head.left_center() + Vec2::new(8., 0.),
        Align2::LEFT_CENTER,
        "STAGE",
        11.,
        MUTED,
    );
    metric(ui, head, x_time, "Duration", MUTED);
    if device {
        metric(ui, head, width - 8., "GPU peak", MUTED);
    }
    for (index, row) in rows.iter().enumerate() {
        let (r, response) = ui.allocate_exact_size(Vec2::new(width, row_height), Sense::hover());
        if index.is_multiple_of(2) {
            ui.painter().rect_filled(r, 5, CARD);
        }
        let tint = if row.seconds.total_cmp(&longest).is_eq() && longest > 0. {
            WARN
        } else {
            MINT
        };
        let mut title = r.shrink2(Vec2::new(8., 0.));
        title.set_width(name_width - 14.);
        let painter = ui.painter().with_clip_rect(title.intersect(ui.clip_rect()));
        painter.text(
            title.left_center(),
            Align2::LEFT_CENTER,
            row.title,
            FontId::proportional(13.),
            TEXT,
        );
        if bar_width > 6. && longest > 0. {
            let mut track = Rect::from_min_size(
                pos2(r.left() + name_width, r.center().y - 3.),
                Vec2::new(bar_width, 6.),
            );
            ui.painter().rect_filled(track, 3, LINE);
            let ratio = (row.seconds / longest).clamp(0., 1.) as f32;
            if ratio > 0. {
                track.set_width((bar_width * ratio).max(1.));
                ui.painter().rect_filled(track, 3, tint);
            }
        }
        metric(ui, r, x_time, &duration(row.seconds), TEXT);
        if let Some(gpu) = row.device {
            let peak = gpu.peak_reserved_bytes.div_ceil(1 << 20);
            let value = format!("{} MiB", count(peak));
            metric(ui, r, width - 8., &value, MUTED);
        } else if row.restored {
            metric(ui, r, width - 8., "Restored", MINT);
        } else if device {
            metric(ui, r, width - 8., "—", MUTED);
        }
        response.on_hover_text(stage_details(row));
    }
}

#[expect(
    clippy::cast_precision_loss,
    reason = "Only display units are rounded. The original byte counts remain in the stage report."
)]
fn payload(bytes: u64) -> String {
    Progress::size(bytes as f64)
}

fn parameter_usage(devices: &[GpuStageMemory]) -> Option<String> {
    if let Some(t) = devices.iter().find_map(|gpu| gpu.texture_transfer) {
        let state = if t.released {
            "   ·   Cache released under memory pressure"
        } else {
            ""
        };
        return Some(format!(
            "Texture blocks   ·   {} reread   ·   {} uploaded   ·   {} reused   ·   {} peak RAM cache{state}",
            payload(t.file_read_bytes),
            payload(t.uploaded_bytes),
            t.block_hits,
            payload(t.peak_host_bytes)
        ));
    }
    let mut stages = 0;
    let mut hits = 0;
    let mut file = 0u64;
    let mut uploaded = 0u64;
    for transfer in devices.iter().filter_map(|gpu| gpu.flow_transfer) {
        stages += 1;
        if transfer.file_read_bytes == 0 {
            hits += 1;
        }
        file = file.checked_add(transfer.file_read_bytes)?;
        uploaded = uploaded.checked_add(transfer.uploaded_bytes)?;
    }
    (stages>0).then(||format!(
        "Turbo parameters   ·   {} read   ·   {} uploaded   ·   {hits} of {stages} passes reused host tensors",
        payload(file),payload(uploaded)
    ))
}

fn stage_details(row: &Stage<'_>) -> String {
    let mut details = format!("{}   ·   {:.5} s", row.title, row.seconds);
    if row.restored {
        details.push_str("\nReused a verified checkpoint. Duration covers validation.");
    }
    if let Some(gpu) = row.device {
        use std::fmt::Write;
        let _ = write!(
            details,
            "\n{} bytes reserved at peak",
            gpu.peak_reserved_bytes
        );
        if let Some(layout) = gpu.attention_layout {
            let label = match layout {
                AttentionLayout::Qkv => "Cached queries, keys and values",
                AttentionLayout::Residual => "Cached attention and residual pages",
                AttentionLayout::Packed => "Packed keys and values with residual pages",
                AttentionLayout::Batched => "Packed keys and values with batched queries",
            };
            let _ = write!(details, "\n{label}");
        }
        if let Some(t) = gpu.texture_transfer {
            let _ = write!(
                details,
                "\n{} deferred weights reread after verification\n{} uploaded during sampling\n{} host cache hits ({} peak)",
                payload(t.file_read_bytes),
                payload(t.uploaded_bytes),
                t.block_hits,
                payload(t.peak_host_bytes)
            );
        }
        if let Some(t) = gpu.flow_transfer {
            let source = if t.file_read_bytes == 0 {
                "Reused verified host tensors".to_owned()
            } else {
                format!("Read {} from the Turbo file", payload(t.file_read_bytes))
            };
            let _ = write!(
                details,
                "\n{source}\n{} tensors uploaded ({})\n{} retained for later passes",
                t.uploaded_tensors,
                payload(t.uploaded_bytes),
                payload(t.retained_host_bytes)
            );
        }
        if let Some(pid) = gpu.session_pid {
            let _ = write!(details, "\nSession process {pid} during this job");
        }
        if let Some(board) = &gpu.board {
            let _ = write!(
                details,
                "\n{} MiB minimum free after reservations in {} readings",
                board.minimum_uncommitted_mib, board.samples
            );
        }
        if let Some(cap) = gpu.allocator_ceiling_mib {
            let _ = write!(details, "\n{cap} MiB allocator ceiling");
        }
    }
    details
}

fn export_breakdown(ui: &mut Ui, job: &JobSnapshot, out: &mut Vec<Command>) {
    if ui.small_button("Back to stage timing").clicked() {
        out.push(Command::Edit(Action::Navigate(Page::Timing)));
    }
    let Some(timing) = job.result.as_ref().and_then(|r| r.export_timing.as_ref()) else {
        ui.label(muted(
            "No export intervals were recorded for this revision.",
        ));
        return;
    };
    if !timing.consistent() {
        ui.colored_label(WARN, "Export phase times are inconsistent.");
        return;
    }
    ui.horizontal_wrapped(|ui| {
        ui.heading("GLB export");
        ui.label(
            RichText::new(duration(
                Duration::from_micros(timing.elapsed_us).as_secs_f64(),
            ))
            .color(MINT),
        );
    });
    ui.label(muted(
        "These intervals make up the GLB export stage. Bars use its longest step for scale.",
    ));
    let rows = timing
        .phases
        .iter()
        .map(|part| {
            Stage::new(
                &part.name,
                Duration::from_micros(part.elapsed_us).as_secs_f64(),
                &[],
            )
        })
        .collect::<Vec<_>>();
    ui.scope(|ui| {
        ui.spacing_mut().item_spacing.y = 2.;
        chart(ui, &rows);
    });
}

fn report(ui: &mut Ui, job: &JobSnapshot, out: &mut Vec<Command>) {
    ui.horizontal_wrapped(|ui| {
        ui.heading("Stage timing");
        ui.label(muted(format!("#{}", &job.id.to_string()[..8])));
        ui.label(RichText::new(elapsed(job.elapsed_ms)).color(MINT));
        if job
            .result
            .as_ref()
            .is_some_and(|r| r.export_timing.is_some())
            && ui.small_button("Export timing").clicked()
        {
            out.push(Command::Edit(Action::Navigate(Page::ExportTiming)));
        }
    });
    let devices = job.measured_gpu_stages();
    if let Some(result) = &job.result {
        let kandinsky = job.backend == Some(Backend::NativeKandinsky);
        let mut rows: Vec<_> = result
            .stage_seconds
            .iter()
            .filter(|(_, s)| s.is_finite() && **s >= 0.)
            .map(|(key, seconds)| {
                if kandinsky {
                    Stage::kandinsky(key, *seconds, devices)
                } else {
                    Stage::new(key, *seconds, devices)
                }
            })
            .collect();
        rows.sort_by_key(|row| row.order);
        if kandinsky {
            let restored = rows.iter().filter(|s| s.restored).count();
            if let Some(origin) = &job.geometry_source {
                ui.label(muted(format!(
                    "Kandinsky3D   ·   Textures for shape #{}",
                    origin.short_id()
                )))
                .on_hover_text(&origin.sha256);
            }
            if restored == 0 && job.geometry_source.is_none() {
                ui.label(muted("Kandinsky3D   ·   Native CUDA"));
            } else if restored > 0 {
                let note = if restored == 1 {
                    "1 stage restored. Its time covers checkpoint validation.".to_owned()
                } else {
                    format!("{restored} stages restored. Their times cover checkpoint validation.")
                };
                ui.label(muted(note));
            }
        } else if result.reused_surface == Some(true) {
            ui.label(muted("Rebake from the reduced surface"));
        } else if result.reused_index == Some(true) {
            ui.label(muted("Rebake from indexed geometry and materials"));
        } else if result.reused_decode == Some(true) {
            ui.label(muted("Rebake from retained geometry and materials"));
        } else if let Some(backend) = job.backend {
            ui.label(muted(format!(
                "{}   ·   {}",
                backend.name(),
                if result.warm == Some(true) {
                    "Warm model"
                } else {
                    "Fresh job"
                }
            )));
        }
        if rows.is_empty() {
            ui.label(muted(
                "No individual stage times were recorded for this job.",
            ));
        } else {
            ui.scope(|ui| {
                ui.spacing_mut().item_spacing.y = 3.;
                chart(ui, &rows);
            });
            ui.add_space(3.);
            ui.label(muted("Bars show duration relative to the longest recorded stage. Total elapsed time includes worker overhead."));
        }
    } else {
        ui.label(&job.stage);
        if let Some(step) = &job.stage_progress {
            ui.label(muted(step.label()));
        }
        if job.state.terminal() {
            ui.label(muted(
                "This job ended before the full timing report was saved.",
            ));
        } else {
            ui.label(muted(
                "The stage chart will appear when generation finishes.",
            ));
        }
    }
    if !devices.is_empty() {
        ui.label(muted("GPU peaks are private allocator reservations in separate stages. A dash means no separate measurement."));
        if let Some(text) = parameter_usage(devices) {
            ui.label(muted(text));
        }
        sample_summary(ui, devices);
    }
}

pub(super) fn draw(ui: &mut Ui, rect: Rect, frame: &Frame, out: &mut Vec<Command>) {
    ui.painter().rect_filled(rect, 10, PANEL);
    let mut content = area(ui, "stage-timing", rect.shrink2(Vec2::new(16., 12.)), false);
    let state = &frame.window.state;
    let id = state.studio.current().resource.job.as_ref();
    let job = id.and_then(|id| state.jobs.iter().find(|j| j.id == *id));
    ScrollArea::vertical()
        .id_salt((
            "timing",
            id.map(ToString::to_string),
            state.studio.current().page.label(),
        ))
        .auto_shrink([false, false])
        .show(&mut content, |ui| {
            if let Some(job) = job {
                if state.studio.current().page == Page::ExportTiming {
                    export_breakdown(ui, job, out);
                } else {
                    report(ui, job, out);
                }
            } else {
                ui.heading("Stage timing");
                ui.label(muted(
                    "Open a revision in Jobs to see recorded stage times.",
                ));
            }
        });
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn kandinsky_matches_execution_order_including_reused_stages() {
        let names = [
            "image",
            "coarse-flow",
            "coarse-surface",
            "anchors",
            "detail-flow",
            "detail-surface",
            "reduction",
            "texture-layout",
            "texture-views",
            "texture-encode",
            "texture-flow",
            "texture-decode",
            "texture-bake",
        ];
        for (order, key) in names.iter().enumerate() {
            let current = Stage::kandinsky(key, 0.5, &[]);
            assert_eq!(usize::from(current.order), order);
            assert!(!current.restored);
            let label = format!("restored {key}");
            let restored = Stage::kandinsky(&label, 0.1, &[]);
            assert_eq!(current.title, restored.title);
            assert_eq!(current.order, restored.order);
            assert!(restored.restored && restored.device.is_none());
        }
    }

    #[test]
    fn stages_follow_execution_order_and_preserve_unknown_names() {
        let row = |name| Stage::new(name, 1.0, &[]);
        assert!(row("shape_512").order < row("shape_1024").order);
        assert_eq!(row("texture sampling").order, row("texture").order);
        assert_eq!(row("native GLB export").title, "GLB export");
        assert_eq!(row("custom operation").title, "custom operation");
        assert_eq!(duration(0.125), "125 ms");
        assert_eq!(duration(93.2), "1m 33s");
        assert_eq!(duration(1.5), "1.50 s");
    }
}
