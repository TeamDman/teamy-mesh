#[cfg(windows)]
use std::env;
#[cfg(windows)]
use std::fs::File;

fn launch() -> eyre::Result<()> {
    // The optional worker includes this entry point, even in all-features builds.
    #[cfg(all(windows, feature = "desktop"))]
    if env!("CARGO_BIN_NAME") == "teamy-mesh" && env::args_os().len() == 1 {
        return teamy_mesh::launch_studio();
    }
    teamy_mesh::main()
}

fn main() -> eyre::Result<()> {
    let result = launch();
    #[cfg(windows)]
    if let Err(error) = &result
        && let Some(path) = env::var_os("TEAMY_MESH_DIAGNOSTIC")
    {
        use std::io::Write;
        // Detached owners have no inherited stderr. Never overwrite a diagnostic.
        if let Ok(mut file) = File::create_new(path) {
            let _ = writeln!(file, "{error:#}");
        }
    }
    result
}
