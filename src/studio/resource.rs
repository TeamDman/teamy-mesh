use crate::sdk::Client;
use crate::sdk::JobId;
use eyre::Result;
use eyre::ensure;
use facet::Facet;
use std::path::PathBuf;
/// Semantic identity of an input, inspected result or a generation revision.
#[derive(Clone, Debug, Facet, PartialEq, Eq, Default)]
pub struct Resource {
    pub image: Option<PathBuf>,
    pub glb: Option<PathBuf>,
    pub job: Option<JobId>,
    /// An explicit offline grid. Managed job grids come from job receipts.
    #[facet(default)]
    pub volume: Option<PathBuf>,
}
impl Resource {
    /// Local example already cached with the TRELLIS.2 reference fixtures.
    ///
    /// # Errors
    /// Requires both the synthetic caddy source and its archived GLB.
    pub fn example(client: &Client) -> Result<Self> {
        let config = client.configuration()?;
        let root = config
            .weights
            .parent()
            .ok_or_else(|| eyre::eyre!("Cannot locate the local example"))?;
        Self::paths(
            Some(root.join("caddy-input/input.png")),
            Some(root.join("turbo-hybrid-02/run-04/model.glb")),
        )
    }
    /// # Errors
    /// Requires an existing regular file. Canonical paths distinguish identical names under different roots.
    pub fn paths(image: Option<PathBuf>, glb: Option<PathBuf>) -> Result<Self> {
        Self::files(image, glb, None)
    }
    /// Open any combination of a source, final model and intermediate grid.
    ///
    /// # Errors
    /// Rejects missing or non-file resources.
    pub fn files(
        image: Option<PathBuf>,
        glb: Option<PathBuf>,
        volume: Option<PathBuf>,
    ) -> Result<Self> {
        let normalize = |p: PathBuf| -> Result<PathBuf> {
            ensure!(p.is_file(), "Selected file is unavailable: {}", p.display());
            let path = p.canonicalize()?;
            #[cfg(windows)]
            if let Some(s) = path.to_str().and_then(|s| s.strip_prefix(r"\\?\"))
                && s.as_bytes().get(1) == Some(&b':')
            {
                return Ok(PathBuf::from(s));
            }
            Ok(path)
        };
        Ok(Self {
            image: image.map(normalize).transpose()?,
            glb: glb.map(normalize).transpose()?,
            job: None,
            volume: volume.map(normalize).transpose()?,
        })
    }
    #[must_use]
    pub fn title(&self) -> String {
        if let Some(id) = &self.job {
            return format!(
                "Revision {}",
                id.to_string().chars().take(7).collect::<String>()
            );
        }
        let name = self
            .volume
            .as_ref()
            .or(self.image.as_ref())
            .or(self.glb.as_ref())
            .and_then(|p| p.file_stem())
            .and_then(|s| s.to_str());
        name.map_or_else(|| "New model".to_owned(), str::to_owned)
    }
}
