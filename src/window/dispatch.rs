use super::Reply;
use super::Request;
use super::Window;
use crate::sdk::JobId;
use crate::sdk::read_record;
use crate::sdk::replace;
use eyre::Result;
use eyre::ensure;
use std::fs;
use std::io::ErrorKind;
use std::path::Path;

/// The IO owner claims an individual request before dispatch. Atomic replies are published
/// only after the semantic operation, including any requested screenshot, completes.
pub(crate) fn respond(
    dir: &Path,
    mut handle: impl FnMut(Request, &Path) -> Result<Window>,
) -> Result<()> {
    for entry in fs::read_dir(dir.join("inbox"))? {
        let input = entry?.path();
        if input.extension().and_then(|s| s.to_str()) != Some("json") {
            continue;
        }
        let id = input
            .file_stem()
            .unwrap_or_default()
            .to_string_lossy()
            .parse::<JobId>()?;
        let claimed = dir.join(format!("{id}.claimed"));
        if let Err(error) = fs::rename(&input, &claimed) {
            if error.kind() == ErrorKind::NotFound {
                continue;
            }
            return Err(error.into());
        }
        let result = (|| -> Result<Window> {
            let request: Request = read_record(&claimed)?;
            ensure!(
                dir.file_name().and_then(|s| s.to_str()) == Some(&request.window),
                "Wrong owner for this request"
            );
            handle(request, &dir.join(format!("{id}.png")))
        })();
        let reply = match result {
            Ok(window) => Reply {
                window: Some(window),
                error: None,
            },
            Err(e) => Reply {
                window: None,
                error: Some(format!("{e:#}")),
            },
        };
        replace(&dir.join(format!("{id}.reply")), &reply)?;
        fs::remove_file(claimed)?;
        break;
    }
    Ok(())
}
