#[cfg(windows)]
use std::env;
#[cfg(windows)]
use std::fs::File;
fn main() -> eyre::Result<()> {
    let result = teamy_mesh::main();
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
