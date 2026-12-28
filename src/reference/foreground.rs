//! Read only the foreground executable's origin and class locally. Never retain
//! or log names, titles, process arguments, image data or window handles.
#[cfg(windows)]
use windows::Win32::System::Threading::OpenProcess;
#[cfg(windows)]
use windows::Win32::System::Threading::PROCESS_NAME_WIN32;
#[cfg(windows)]
use windows::Win32::System::Threading::PROCESS_QUERY_LIMITED_INFORMATION;
#[cfg(windows)]
use windows::Win32::System::Threading::QueryFullProcessImageNameW;
#[cfg(windows)]
use windows::Win32::UI::WindowsAndMessaging::GetClassNameW;
#[cfg(windows)]
use windows::Win32::UI::WindowsAndMessaging::GetForegroundWindow;
#[cfg(windows)]
use windows::Win32::UI::WindowsAndMessaging::GetWindowThreadProcessId;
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
pub(super) fn game_window() -> bool {
    // SAFETY: Borrow the current foreground HWND for read-only queries. No
    // window ownership, input events, focus commands or callbacks are involved.
    let window = unsafe { GetForegroundWindow() };
    if window.is_invalid() {
        return false;
    }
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
    let path = executable(pid).unwrap_or_default();
    game_origin(&path, &class)
}

#[cfg(windows)]
fn executable(pid: u32) -> Option<String> {
    if pid == 0 {
        return None;
    }
    // SAFETY: Query-only access. Adopt the sole returned owned handle immediately.
    let handle = unsafe { OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, false, pid) }.ok()?;
    // SAFETY: OpenProcess returned a single owned handle and no aliases are retained.
    let process = unsafe { Owned::new(handle) };
    let mut path = vec![0_u16; 32_768];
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
    #[test]
    fn distinguish_foreground_game_and_resident_tools() {
        assert!(game_origin(r"F:\SteamApps\common\Test\game.exe", ""));
        assert!(game_origin("D:/demo-Win64-Shipping.exe", ""));
        assert!(game_origin("", "UnityWndClass"));
        assert!(!game_origin(r"C:\apps\teamy-transcriber.exe", ""));
        assert!(!game_origin(
            "C:/Epic Games/Launcher/Portal/EpicGamesLauncher.exe",
            ""
        ));
        assert!(!game_origin("C:/Steam/steam.exe", ""));
        assert!(!game_origin("", ""));
    }
}
