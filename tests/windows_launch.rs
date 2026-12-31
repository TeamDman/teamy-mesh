//! Exercise the installed-style entry point without opening a window on the test desktop.
#![cfg(all(windows, feature = "desktop"))]

use std::fs::File;
use std::io;
use std::io::Read;
use std::io::Seek;
use std::io::SeekFrom;
use std::os::windows::process::CommandExt;
use std::process::Command;
use std::process::Output;
use teamy_mesh::sdk::Configuration;
use windows::Win32::System::Threading::CREATE_NO_WINDOW;

const EXE: &str = env!("CARGO_BIN_EXE_teamy-mesh");

fn launch(args: &[&str]) -> Output {
    let profile = tempfile::tempdir().expect("isolated Mesh profile");
    Command::new(EXE)
        .current_dir(profile.path())
        .args(args)
        .creation_flags(CREATE_NO_WINDOW.0)
        .env("TEAMY_MESH_HOME", profile.path())
        .env("TEAMY_MESH_CACHE", profile.path().join("cache"))
        .env_remove("TEAMY_MESH_DIAGNOSTIC")
        // This fails inside the Studio owner before starting a native event loop.
        .env("TEAMY_MESH_WINDOW", "invalid")
        .output()
        .expect("invoke Mesh")
}

#[test]
fn no_arguments_and_gui_reach_the_same_studio_owner() {
    for args in [&[][..], &["gui"][..]] {
        let output = launch(args);
        let err = String::from_utf8_lossy(&output.stderr);
        assert!(!output.status.success(), "{args:?} unexpectedly succeeded");
        assert!(err.contains("Invalid Mesh id"), "{args:?}: {err}");
        assert!(output.stdout.is_empty(), "{args:?} printed CLI help");
    }
}

#[test]
fn explicit_cli_arguments_stay_on_the_cli() {
    let help = launch(&["--help"]);
    assert!(help.status.success());
    assert!(String::from_utf8_lossy(&help.stdout).contains("gui"));

    let shown = launch(&["--output-format", "json", "config", "show"]);
    assert!(shown.status.success());
    let json = String::from_utf8(shown.stdout).expect("UTF-8 stdout");
    let _: Configuration = facet_json::from_str(&json).expect("config JSON");

    let error = launch(&["not-a-command"]);
    assert!(!error.status.success());
    assert!(!String::from_utf8_lossy(&error.stderr).contains("Invalid Mesh id"));
}

#[test]
fn windows_executable_keeps_the_console_subsystem() -> io::Result<()> {
    // The PE subsystem is at offset 68 in both PE32 and PE32+ optional headers.
    let mut file = File::open(EXE)?;
    file.seek(SeekFrom::Start(0x3c))?;
    let mut value = [0; 4];
    file.read_exact(&mut value)?;
    let pe = u64::from(u32::from_le_bytes(value));
    file.seek(SeekFrom::Start(pe))?;
    file.read_exact(&mut value)?;
    assert_eq!(&value, b"PE\0\0");
    file.seek(SeekFrom::Start(pe + 4 + 20 + 68))?;
    let mut subsystem = [0; 2];
    file.read_exact(&mut subsystem)?;
    assert_eq!(u16::from_le_bytes(subsystem), 3, "Windows CUI subsystem");
    Ok(())
}
