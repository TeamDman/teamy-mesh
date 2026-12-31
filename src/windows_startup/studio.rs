use crate::paths::AppHome;
use std::env;
use std::ffi::OsString;
use std::fs::File;
use std::io::Write;
use std::process;
use uuid::Uuid;
use windows::Win32::Foundation::HANDLE;
use windows::Win32::System::Console::CONSOLE_MODE;
use windows::Win32::System::Console::FreeConsole;
use windows::Win32::System::Console::GetConsoleMode;
use windows::Win32::System::Console::GetConsoleProcessList;
use windows::Win32::System::Console::GetStdHandle;
use windows::Win32::System::Console::STD_ERROR_HANDLE;
use windows::Win32::System::Console::STD_INPUT_HANDLE;
use windows::Win32::System::Console::STD_OUTPUT_HANDLE;
use windows::Win32::System::Console::SetStdHandle;

/// Windows desktop entry point for the no-argument application launch.
/// Call only at process startup. A shared PowerShell console stays attached.
///
/// # Errors
/// Returns the same startup errors as the explicit GUI command.
pub fn launch_studio() -> eyre::Result<()> {
    let detached = detach_private_console();
    let result = crate::run([OsString::from("gui")]);
    // A background caller can also own a private console. Never block it on a dialog.
    // Preserve the original error and respect an explicit diagnostic destination.
    if detached
        && let Err(error) = &result
        && env::var_os("TEAMY_MESH_DIAGNOSTIC").is_none()
        && let Ok(home) = AppHome::resolve()
        && home.ensure_dir().is_ok()
        && let Ok(mut file) =
            File::create_new(home.file_path(&format!("studio-startup-{}.log", Uuid::new_v4())))
    {
        let _ = writeln!(file, "{error:#}");
    }
    result
}

fn detach_private_console() -> bool {
    let mut ids = [0_u32; 2];
    // SAFETY: Windows writes up to two process IDs and returns the full count.
    let count = unsafe { GetConsoleProcessList(&mut ids) };
    if count != 1 || ids[0] != process::id() {
        return false;
    }

    // Remember console streams only. Pipes and redirected files must survive.
    let streams = [STD_INPUT_HANDLE, STD_OUTPUT_HANDLE, STD_ERROR_HANDLE].map(|stream| {
        // SAFETY: Query a predefined standard stream without taking ownership.
        let handle = unsafe { GetStdHandle(stream) }.ok()?;
        let mut mode = CONSOLE_MODE::default();
        // SAFETY: The mode is writable and the borrowed handle is still attached.
        unsafe { GetConsoleMode(handle, &raw mut mode) }.ok()?;
        Some(stream)
    });

    // SAFETY: This affects only our own process and leaves shared consoles alone.
    if unsafe { FreeConsole() }.is_err() {
        return false;
    }
    for stream in streams.into_iter().flatten() {
        // SAFETY: Drop stale console references before any child processes are spawned.
        let _ = unsafe { SetStdHandle(stream, HANDLE::default()) };
    }
    true
}
