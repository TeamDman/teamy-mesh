//! One read-only NVIDIA snapshot. Never retain a process path or command line.
use super::Sample;
use crate::reference::foreground::game_origin;
use crate::sdk::GpuBlocker;
use eyre::Result;
use eyre::ensure;
use eyre::eyre;
use roxmltree::Document;
use roxmltree::Node;
use roxmltree::ParsingOptions;

fn child<'a, 'i>(node: Node<'a, 'i>, tag: &str) -> Result<Node<'a, 'i>> {
    let mut matches = node.children().filter(|n| n.has_tag_name(tag));
    let first = matches
        .next()
        .ok_or_else(|| eyre!("Missing GPU telemetry field {tag}"))?;
    ensure!(
        matches.next().is_none(),
        "Ambiguous GPU telemetry field {tag}"
    );
    Ok(first)
}

fn field<'a>(node: Node<'a, '_>, tag: &str) -> Result<&'a str> {
    child(node, tag)?
        .text()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .ok_or_else(|| eyre!("Empty GPU telemetry field {tag}"))
}

fn quantity(node: Node<'_, '_>, tag: &str, unit: &str) -> Result<u32> {
    Ok(field(node, tag)?
        .strip_suffix(unit)
        .ok_or_else(|| eyre!("Invalid GPU telemetry unit for {tag}"))?
        .trim()
        .parse()?)
}

fn conflict(entry: Node<'_, '_>, own_pid: u32) -> Option<GpuBlocker> {
    let pid = field(entry, "pid").ok().and_then(|s| s.parse::<u32>().ok());
    if pid == Some(own_pid) {
        return None;
    }
    let path = field(entry, "process_name").unwrap_or_default();
    let kind = field(entry, "type").unwrap_or_default();
    if game_origin(path, "") {
        return Some(GpuBlocker::Game);
    }
    if pid.is_none()
        || path.is_empty()
        || path.starts_with('[')
        || [
            "N/A",
            "Unknown",
            "Not Supported",
            "Insufficient Permissions",
            "Access Denied",
        ]
        .iter()
        .any(|v| path.eq_ignore_ascii_case(v))
        || !matches!(kind, "C" | "G" | "C+G")
    {
        return Some(GpuBlocker::Unverified);
    }
    // WDDM labels many ordinary desktop windows C+G. Only recognized
    // inference workers and WSL count as conflicts among those entries.
    let name = path
        .rsplit(['\\', '/'])
        .next()
        .unwrap_or_default()
        .to_ascii_lowercase();
    match (name.as_str(), kind) {
        ("teamy-transcriber.exe", _) | (_, "G") => None,
        ("vmmemwsl" | "vmmem" | "wslhost.exe", _) => Some(GpuBlocker::Wsl),
        (_, "C")
        | (
            "teamy-mesh-native.exe"
            | "teamy-llm.exe"
            | "teamy-embedding-gemma2.exe"
            | "teamy-tts.exe",
            _,
        ) => Some(GpuBlocker::Compute),
        _ => None,
    }
}

impl Sample {
    pub(in crate::reference) fn driver(xml: &str, own_pid: u32) -> Result<Self> {
        // Skip the driver's fixed XML declaration and external DTD. No entity resolution.
        let start = xml
            .find("<nvidia_smi_log>")
            .ok_or_else(|| eyre!("Missing GPU report"))?;
        let document = Document::parse_with_options(
            &xml[start..],
            ParsingOptions {
                allow_dtd: false,
                nodes_limit: 100_000,
            },
        )
        .map_err(|error| eyre!("Invalid GPU report at {}", error.pos()))?;
        let gpu = child(document.root_element(), "gpu")?;
        let memory = child(gpu, "fb_memory_usage")?;
        let usage = child(gpu, "utilization")?;
        let processes = child(gpu, "processes")?;
        ensure!(
            processes.text().is_none_or(|v| v.trim().is_empty()),
            "GPU process inventory unavailable"
        );
        let mut blocker = None;
        for entry in processes.children().filter(Node::is_element) {
            ensure!(
                entry.has_tag_name("process_info"),
                "Unexpected GPU process inventory"
            );
            blocker = blocker.max(conflict(entry, own_pid));
        }
        Self::checked(
            quantity(memory, "free", "MiB")?,
            quantity(memory, "total", "MiB")?,
            quantity(usage, "gpu_util", "%")?,
            blocker,
        )
    }
}

#[cfg(test)]
mod tests {
    use super::GpuBlocker;
    use super::Sample;
    use crate::model::kandinsky::Component;
    use crate::sdk::Exporter;
    use crate::sdk::NativeStage;
    use crate::sdk::Variant;
    use eyre::Result;

    fn board(free: u32, load: u32, processes: &str) -> Result<Sample> {
        Sample::driver(
            &format!(
                r#"<!DOCTYPE nvidia_smi_log SYSTEM "nvsmi.dtd">
            <nvidia_smi_log><gpu>
            <fb_memory_usage><total>24564 MiB</total><free>{free} MiB</free></fb_memory_usage>
            <utilization><gpu_util>{load} %</gpu_util></utilization>
            <processes>{processes}</processes></gpu></nvidia_smi_log>"#
            ),
            42,
        )
    }

    fn task(pid: u32, kind: &str, name: &str) -> String {
        format!(
            "<process_info><pid>{pid}</pid><type>{kind}</type><process_name>{name}</process_name></process_info>"
        )
    }

    #[test]
    fn desktop_and_live_transcription_can_share_a_busy_board() -> Result<()> {
        let tasks = task(7, "C", r"D:\Apps\TEAMY-Transcriber.exe")
            + &task(8, "C+G", "desktop.exe")
            + &task(42, "C", "teamy-mesh-native.exe");
        for (free, load) in [(20_073, 34), (22_000, 100)] {
            let s = board(free, load, &tasks)?;
            let native = s.kandinsky(Component::Geometry, 0)?.native();
            assert!(native.room_for_cold_start);
            assert_eq!(native.utilization_percent, load);
            assert_eq!(native.required_free_mib, 16_974);
            assert!(s.kandinsky(Component::Texture, 0)?.room_for_cold_start);
            let trellis = s.budget(
                Variant::Turbo,
                Exporter::Rust,
                Some(NativeStage::Pipeline),
                None,
                0,
            )?;
            assert!(trellis.eligible);
            assert_eq!(trellis.utilization_percent, load);
            assert_eq!(
                s.budget(Variant::Turbo, Exporter::Hybrid, None, None, 0)?
                    .eligible,
                free >= 20_294
            );
        }
        Ok(())
    }

    #[test]
    fn games_and_foreign_compute_block_even_at_zero_utilization() -> Result<()> {
        for (kind, name, expected) in [
            ("C", "trainer.exe", "compute"),
            ("C", "other-teamy-transcriber.exe", "compute"),
            ("C+G", "teamy-mesh-native.exe", "compute"),
            ("C+G", "VmmemWSL", "wsl"),
            ("G", "D:/SteamApps/common/Test/game.exe", "game"),
            ("C+G", "Demo-Win64-Shipping.exe", "game"),
            ("G", "[Insufficient Permissions]", "unverified"),
            ("C+G", "Insufficient Permissions", "unverified"),
            ("C+G", "Access Denied", "unverified"),
            ("?", "unknown.exe", "unverified"),
        ] {
            let s = board(24_000, 0, &task(17, kind, name))?;
            let k = s.kandinsky(Component::Geometry, 0)?;
            // The isolated launcher uses these exact labels before and during a pass.
            assert_eq!(
                facet_json::to_string(&k.blocker)?,
                format!(r#""{expected}""#)
            );
            assert!(!k.room_for_cold_start && !k.native().room_for_cold_start);
            let native = s.budget(
                Variant::Turbo,
                Exporter::Rust,
                Some(NativeStage::Dino),
                None,
                0,
            )?;
            assert!(!native.eligible);
            assert!(
                !s.budget(Variant::Turbo, Exporter::Hybrid, None, None, 0)?
                    .eligible
            );
        }
        let _ = board(24_000, 0, "N/A").unwrap_err();
        let _ = board(24_000, 101, "").unwrap_err();
        let _ = board(24_565, 0, "").unwrap_err();
        Ok(())
    }

    #[test]
    fn only_a_leased_reference_can_ignore_a_lone_wsl_context() -> Result<()> {
        let wsl = task(17, "C+G", "VmmemWSL");
        let job = task(18, "C", "trainer.exe");
        let game = task(19, "G", "D:/SteamApps/common/Test/game.exe");
        let unknown = task(20, "G", "[Insufficient Permissions]");
        let probe = |list: &str| board(23_000, 7, list).map(|s| s.for_owner(true));
        assert_eq!(probe(&wsl)?.blocker, None);
        assert_eq!(
            probe(&format!("{wsl}{unknown}"))?.blocker,
            Some(GpuBlocker::Unverified)
        );
        assert_eq!(
            probe(&format!("{game}{wsl}"))?.blocker,
            Some(GpuBlocker::Game)
        );
        let mixed = probe(&(wsl + &job))?;
        assert_eq!(mixed.blocker, Some(GpuBlocker::Compute));
        let _ = mixed.reserve(0).unwrap_err();
        assert!(
            !mixed
                .budget(Variant::Turbo, Exporter::Hybrid, None, Some(1024), 0)?
                .eligible
        );
        for entries in [format!("{game}{unknown}"), format!("{unknown}{game}")] {
            let sample = board(1024, 0, &entries)?;
            assert_eq!(sample.blocker, Some(GpuBlocker::Game));
            let report = sample.budget(Variant::Turbo, Exporter::Hybrid, None, None, 0)?;
            let reason = report.reason.unwrap_or_default();
            assert!(!report.eligible && reason.contains("game") && reason.contains("1024"));
        }
        Ok(())
    }

    #[test]
    fn resident_memory_pending_allocations_and_live_reserve_are_still_charged() -> Result<()> {
        let s = board(16_974, 96, &task(17, "C", "teamy-transcriber.exe"))?;
        assert!(
            s.kandinsky(Component::Geometry, 0)?
                .native()
                .room_for_cold_start
        );
        assert!(
            !s.kandinsky(Component::Geometry, 1)?
                .native()
                .room_for_cold_start
        );
        assert!(
            !board(16_973, 0, "")?
                .kandinsky(Component::Geometry, 0)?
                .native()
                .room_for_cold_start
        );
        assert!(s.reserve(16_974 - 2048 + 1).is_err());
        Ok(())
    }
}
