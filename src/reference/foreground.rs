//! Check window classes and executable origins with read-only access. Never retain
//! or log names, titles, process arguments, image data or window handles.
#[cfg(windows)]
use eyre::ensure;
#[cfg(windows)]
use std::cell::Cell;
#[cfg(windows)]
use std::time::Duration;
#[cfg(windows)]
use std::time::Instant;
#[cfg(windows)]
use windows::Win32::Foundation::HWND;
#[cfg(windows)]
use windows::Win32::Foundation::LPARAM;
#[cfg(windows)]
use windows::Win32::System::ProcessStatus::EnumProcesses;
#[cfg(windows)]
use windows::Win32::System::Threading::OpenProcess;
#[cfg(windows)]
use windows::Win32::System::Threading::PROCESS_NAME_WIN32;
#[cfg(windows)]
use windows::Win32::System::Threading::PROCESS_QUERY_LIMITED_INFORMATION;
#[cfg(windows)]
use windows::Win32::System::Threading::QueryFullProcessImageNameW;
#[cfg(windows)]
use windows::Win32::UI::WindowsAndMessaging::EnumWindows;
#[cfg(windows)]
use windows::Win32::UI::WindowsAndMessaging::GetClassNameW;
#[cfg(windows)]
use windows::Win32::UI::WindowsAndMessaging::GetForegroundWindow;
#[cfg(windows)]
use windows::Win32::UI::WindowsAndMessaging::GetWindowThreadProcessId;
#[cfg(windows)]
use windows::Win32::UI::WindowsAndMessaging::IsWindowVisible;
#[cfg(windows)]
use windows::core::BOOL;
#[cfg(windows)]
use windows::core::Owned;
#[cfg(windows)]
use windows::core::PWSTR;

#[cfg(any(windows, test))]
fn game_origin(path: &str, class: &str) -> bool {
    let p = path.to_ascii_lowercase().replace('/', "\\");
    let name = p.rsplit('\\').next().unwrap_or_default();
    if matches!(
        name,
        "steam.exe"
            | "steamwebhelper.exe"
            | "epicgameslauncher.exe"
            | "goggalaxy.exe"
            | "galaxyclient.exe"
            | "teamy-transcriber.exe"
    ) {
        return false;
    }
    p.contains("\\steamapps\\common\\")
        || p.contains("\\xboxgames\\")
        || p.contains("\\gog games\\")
        || p.contains("\\riot games\\")
        || p.contains("\\.minecraft\\")
        || (p.contains("\\epic games\\") && !p.contains("\\launcher\\"))
        || name.ends_with("-win64-shipping.exe")
        || matches!(class, "UnityWndClass" | "UnrealWindow" | "Valve001")
}

#[cfg(windows)]
pub(super) fn game_activity() -> eyre::Result<bool> {
    // SAFETY: This borrowed HWND is only used for immediate read-only queries.
    let window = unsafe { GetForegroundWindow() };
    if !window.is_invalid() && is_game(window) {
        return Ok(true);
    }
    // A game can continue presenting behind another foreground app. Bound
    // the scan cost during a burst of block-level cancellation checks.
    thread_local! {
        static CHECKED: Cell<Option<(Instant,bool,bool)>> = const {Cell::new(None)};
    }
    CHECKED.with(|recent| {
        if let Some((at, detached, found)) = recent.get()
            && detached == window.is_invalid()
            && at.elapsed() < Duration::from_secs(1)
        {
            return Ok(found);
        }
        let mut found = false;
        // SAFETY: EnumWindows is synchronous. The callback borrows this
        // stack slot exclusively for the duration of each invocation.
        unsafe { EnumWindows(Some(check_visible), LPARAM((&raw mut found) as isize)) }?;
        if !found && window.is_invalid() {
            found = game_process()?;
        }
        recent.set(Some((Instant::now(), window.is_invalid(), found)));
        Ok(found)
    })
}

/// A detached worker can be unable to query the interactive desktop. In
/// that case also check local image origins without inspecting arguments,
/// window text or VRAM occupancy. Only a boolean result survives this call.
#[cfg(windows)]
fn game_process() -> eyre::Result<bool> {
    let mut ids = vec![0_u32; 1024];
    loop {
        let capacity = u32::try_from(size_of_val(ids.as_slice()))?;
        let mut used = 0;
        // SAFETY: Both pointers are writable and valid throughout this synchronous call.
        // capacity is the actual byte length of the vector's initialized PID storage.
        unsafe { EnumProcesses(ids.as_mut_ptr(), capacity, &raw mut used) }?;
        let bytes = usize::try_from(used)?;
        ensure!(
            used > 0 && used <= capacity && bytes.is_multiple_of(size_of::<u32>()),
            "Invalid process list size"
        );
        if used < capacity {
            ids.truncate(bytes / size_of::<u32>());
            break;
        }
        ensure!(
            ids.len() < 65_536,
            "Cannot obtain a complete local process list"
        );
        ids.resize(ids.len() * 2, 0);
    }
    let mut buffer = vec![0_u16; 32_768];
    Ok(ids
        .into_iter()
        .any(|id| executable(id, &mut buffer).is_some_and(|path| game_origin(&path, ""))))
}

#[cfg(windows)]
unsafe extern "system" fn check_visible(window: HWND, data: LPARAM) -> BOOL {
    // SAFETY: Only game_activity calls this callback. Its stack slot stays
    // valid and is not accessed elsewhere until EnumWindows returns.
    let found = unsafe { &mut *(data.0 as *mut bool) };
    // SAFETY: The enumerator supplies a borrowed top-level window handle.
    if !*found && unsafe { IsWindowVisible(window) }.as_bool() {
        *found = is_game(window);
    }
    BOOL(1)
}

#[cfg(windows)]
fn is_game(window: HWND) -> bool {
    let mut pid = 0;
    let mut buffer = [0_u16; 128];
    // SAFETY: The class buffer and DWORD are writable for the duration of each
    // call. A disappearing window may yield a zero length or PID.
    unsafe { GetWindowThreadProcessId(window, Some(&raw mut pid)) };
    // SAFETY: Windows writes at most the provided UTF-16 slice length.
    let len = unsafe { GetClassNameW(window, &mut buffer) };
    let class = String::from_utf16_lossy(
        buffer
            .get(..usize::try_from(len).unwrap_or_default())
            .unwrap_or_default(),
    );
    let path = executable(pid, &mut vec![0_u16; 32_768]).unwrap_or_default();
    game_origin(&path, &class)
}

#[cfg(windows)]
fn executable(pid: u32, path: &mut [u16]) -> Option<String> {
    if pid == 0 {
        return None;
    }
    // SAFETY: Query-only access. Adopt the sole returned owned handle immediately.
    let handle = unsafe { OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, false, pid) }.ok()?;
    // SAFETY: OpenProcess returned a single owned handle and no aliases are retained.
    let process = unsafe { Owned::new(handle) };
    let mut len = u32::try_from(path.len()).ok()?;
    // SAFETY: The live process handle and owned path buffer remain valid. len is
    // initialized to the available character count and bounds checked on exit.
    unsafe {
        QueryFullProcessImageNameW(
            *process,
            PROCESS_NAME_WIN32,
            PWSTR(path.as_mut_ptr()),
            &raw mut len,
        )
    }
    .ok()?;
    Some(String::from_utf16_lossy(
        path.get(..usize::try_from(len).ok()?)?,
    ))
}

#[cfg(test)]
mod tests {
    use super::game_origin;
    #[cfg(windows)]
    #[test]
    fn detached_guard_can_query_image_origins_without_stealing_focus() -> eyre::Result<()> {
        use std::process;
        let mut buffer = vec![0_u16; 32_768];
        let path = super::executable(process::id(), &mut buffer);
        assert!(path.is_some_and(|p| p.to_ascii_lowercase().ends_with(".exe")));
        let _ = super::game_process()?;
        Ok(())
    }
    #[test]
    fn distinguish_foreground_game_and_resident_tools() {
        assert!(game_origin(r"F:\SteamApps\common\Test\game.exe", ""));
        assert!(game_origin("D:/demo-Win64-Shipping.exe", ""));
        assert!(game_origin("", "UnityWndClass"));
        assert!(game_origin("G:/XboxGames/Racing/game.exe", ""));
        assert!(game_origin("G:/GOG Games/Roleplay/game.exe", ""));
        assert!(!game_origin(
            "G:/SteamApps/common/Tools/teamy-transcriber.exe",
            "UnrealWindow"
        ));
        assert!(!game_origin(r"C:\apps\teamy-transcriber.exe", ""));
        assert!(!game_origin(
            "C:/Epic Games/Launcher/Portal/EpicGamesLauncher.exe",
            ""
        ));
        assert!(!game_origin("C:/Steam/steam.exe", ""));
        assert!(!game_origin("", ""));
    }
}
