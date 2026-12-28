//! Checked navigation of third-party JSON. Internal messages use typed Facet records.
use eyre::Result;
use eyre::ensure;
use eyre::eyre;
use facet_value::Value;

pub(crate) trait Node {
    fn field(&self, key: &str) -> Result<&Value>;
    fn maybe(&self, key: &str) -> Option<&Value>;
    fn list(&self) -> Result<&[Value]>;
    fn at(&self, index: usize) -> Result<&Value>;
    fn only(&self, key: &str) -> Result<&Value>;
    fn uint(&self) -> Result<usize>;
    fn index(&self, key: &str) -> Result<usize>;
    fn default_index(&self, key: &str, default: usize) -> Result<usize>;
    fn number(&self) -> Result<f64>;
    fn string(&self) -> Result<&str>;
    fn boolean(&self) -> Result<bool>;
}
impl Node for Value {
    fn field(&self, key: &str) -> Result<&Value> {
        self.maybe(key).ok_or_else(|| eyre!("Missing field {key}"))
    }
    fn maybe(&self, key: &str) -> Option<&Value> {
        self.as_object()?.get(key)
    }
    fn list(&self) -> Result<&[Value]> {
        Ok(self
            .as_array()
            .ok_or_else(|| eyre!("Expected a JSON array"))?
            .as_slice())
    }
    fn at(&self, index: usize) -> Result<&Value> {
        self.list()?
            .get(index)
            .ok_or_else(|| eyre!("Table index {index} out of bounds"))
    }
    fn only(&self, key: &str) -> Result<&Value> {
        let list = self.field(key)?.list()?;
        ensure!(list.len() == 1, "Expected a single entry in {key}");
        Ok(&list[0])
    }
    fn uint(&self) -> Result<usize> {
        Ok(usize::try_from(
            self.as_number()
                .and_then(facet_value::VNumber::to_u64)
                .ok_or_else(|| eyre!("Expected a nonnegative integer"))?,
        )?)
    }
    fn index(&self, key: &str) -> Result<usize> {
        self.field(key)?.uint()
    }
    fn default_index(&self, key: &str, default: usize) -> Result<usize> {
        self.maybe(key).map_or(Ok(default), Self::uint)
    }
    fn number(&self) -> Result<f64> {
        let v = self
            .as_number()
            .ok_or_else(|| eyre!("Expected a numeric value"))?
            .to_f64_lossy();
        ensure!(v.is_finite(), "Expected a finite number");
        Ok(v)
    }
    fn string(&self) -> Result<&str> {
        Ok(self
            .as_string()
            .ok_or_else(|| eyre!("Expected a string"))?
            .as_str())
    }
    fn boolean(&self) -> Result<bool> {
        self.as_bool().ok_or_else(|| eyre!("Expected a boolean"))
    }
}
