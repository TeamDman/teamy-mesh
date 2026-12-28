use eyre::Result;
use eyre::ensure;
use facet::Facet;
use std::fmt;
use std::str::FromStr;
use uuid::Uuid;

/// Process-independent identifier. Validate again after reading untrusted records.
#[derive(Clone, Debug, Facet, Eq, PartialEq, Hash)]
#[facet(transparent)]
pub struct JobId(String);
impl JobId {
    pub(crate) fn new() -> Self {
        Self(Uuid::new_v4().simple().to_string())
    }
    pub(crate) fn checked(&self) -> Result<&str> {
        ensure!(
            self.0.len() == 32
                && self
                    .0
                    .bytes()
                    .all(|b| b.is_ascii_hexdigit() && !b.is_ascii_uppercase()),
            "Invalid Mesh id"
        );
        Ok(&self.0)
    }
}
impl FromStr for JobId {
    type Err = eyre::Report;
    fn from_str(s: &str) -> Result<Self> {
        let id = Self(s.to_owned());
        id.checked()?;
        Ok(id)
    }
}
impl fmt::Display for JobId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.0)
    }
}
