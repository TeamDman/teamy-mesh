//! Launch independent owners without forwarding caller handles. On Windows even with
//! stdio redirected, inheritable handles can keep a PowerShell pipeline open until exit.
use eyre::Result;
use std::path::Path;
use std::process::Command;

#[cfg(not(windows))]
pub(crate) fn spawn(command: &mut Command, log: &Path, _idle: bool) -> Result<std::process::Child> {
    use std::process::Stdio;
    Ok(command
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(std::fs::File::create_new(log)?)
        .spawn()?)
}

#[cfg(windows)]
pub(crate) use win::spawn;
#[cfg(windows)]
mod win {
    use super::Command;
    use super::Path;
    use super::Result;
    use eyre::ensure;
    use std::env;
    use std::ffi::OsStr;
    use std::io;
    use std::iter::once;
    use std::iter::repeat_n;
    use std::os::windows::ffi::OsStrExt;
    use std::os::windows::process::ExitStatusExt;
    use std::process::ExitStatus;
    use windows::Win32::Foundation::HANDLE;
    use windows::Win32::Foundation::WAIT_OBJECT_0;
    use windows::Win32::Foundation::WAIT_TIMEOUT;
    use windows::Win32::System::Threading::CREATE_NO_WINDOW;
    use windows::Win32::System::Threading::CREATE_UNICODE_ENVIRONMENT;
    use windows::Win32::System::Threading::CreateProcessW;
    use windows::Win32::System::Threading::GetExitCodeProcess;
    use windows::Win32::System::Threading::IDLE_PRIORITY_CLASS;
    use windows::Win32::System::Threading::PROCESS_INFORMATION;
    use windows::Win32::System::Threading::STARTUPINFOW;
    use windows::Win32::System::Threading::WaitForSingleObject;
    use windows::core::Owned;
    use windows::core::PCWSTR;
    use windows::core::PWSTR;

    pub(crate) struct Child(Owned<HANDLE>);
    impl Child {
        pub(crate) fn try_wait(&mut self) -> io::Result<Option<ExitStatus>> {
            // SAFETY: The owned process handle remains live for the duration of the call.
            match unsafe { WaitForSingleObject(*self.0, 0) } {
                WAIT_TIMEOUT => Ok(None),
                WAIT_OBJECT_0 => {
                    let mut code = 0;
                    // SAFETY: The code is writable and the process has signalled.
                    unsafe { GetExitCodeProcess(*self.0, &raw mut code) }
                        .map_err(io::Error::other)?;
                    Ok(Some(ExitStatus::from_raw(code)))
                }
                _ => Err(io::Error::last_os_error()),
            }
        }
    }
    fn quote(value: &OsStr) -> io::Result<Vec<u16>> {
        let mut result = vec![u16::from(b'"')];
        let mut slashes = 0usize;
        for unit in value.encode_wide() {
            if unit == 0 {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidInput,
                    "argument contains NUL",
                ));
            }
            if unit == u16::from(b'\\') {
                slashes += 1;
                continue;
            }
            let count = if unit == u16::from(b'"') {
                slashes * 2 + 1
            } else {
                slashes
            };
            result.extend(repeat_n(u16::from(b'\\'), count));
            result.push(unit);
            slashes = 0;
        }
        result.extend(repeat_n(u16::from(b'\\'), slashes * 2));
        result.push(u16::from(b'"'));
        Ok(result)
    }

    fn environment(command: &Command, log: &Path) -> Result<Vec<u16>> {
        let mut pairs = env::vars_os().collect::<Vec<_>>();
        for (name, value) in command.get_envs().chain(once((
            OsStr::new("TEAMY_MESH_DIAGNOSTIC"),
            Some(log.as_os_str()),
        ))) {
            // Only our fixed ASCII names are set or removed.
            pairs.retain(|(key, _)| !key.eq_ignore_ascii_case(name));
            if let Some(value) = value {
                pairs.push((name.to_owned(), value.to_owned()));
            }
        }
        pairs.sort_by_cached_key(|(key, _)| {
            key.to_string_lossy()
                .to_uppercase()
                .encode_utf16()
                .collect::<Vec<_>>()
        });
        let mut block = Vec::new();
        for (key, value) in pairs {
            let start = block.len();
            block.extend(key.encode_wide());
            block.push(u16::from(b'='));
            block.extend(value.encode_wide());
            ensure!(!block[start..].contains(&0), "NUL in environment");
            block.push(0);
        }
        block.push(0);
        Ok(block)
    }

    pub(crate) fn spawn(command: &mut Command, log: &Path, idle: bool) -> Result<Child> {
        let mut executable = command.get_program().encode_wide().collect::<Vec<_>>();
        let mut line = quote(command.get_program())?;
        executable.push(0);
        for arg in command.get_args() {
            line.push(u16::from(b' '));
            line.extend(quote(arg)?);
        }
        line.push(0);
        let env = environment(command, log)?;
        let start = STARTUPINFOW {
            cb: u32::try_from(size_of::<STARTUPINFOW>())?,
            ..Default::default()
        };
        let mut info = PROCESS_INFORMATION::default();
        let mut flags = CREATE_NO_WINDOW | CREATE_UNICODE_ENVIRONMENT;
        if idle {
            flags |= IDLE_PRIORITY_CLASS;
        }
        // SAFETY: All buffers are valid and terminated for this call. Inheritance is disabled.
        unsafe {
            CreateProcessW(
                PCWSTR(executable.as_ptr()),
                Some(PWSTR(line.as_mut_ptr())),
                None,
                None,
                false,
                flags,
                Some(env.as_ptr().cast()),
                PCWSTR::null(),
                &raw const start,
                &raw mut info,
            )
        }?;
        // SAFETY: Successful process creation transfers ownership of two distinct handles.
        let process = unsafe { Owned::new(info.hProcess) };
        // SAFETY: The thread handle is new, owned, and not needed once launched.
        drop(unsafe { Owned::new(info.hThread) });
        Ok(Child(process))
    }
}
