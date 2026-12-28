use super::picker::Picker;
use crate::studio::Action;
use crate::window::Geometry;

#[derive(Debug)]
pub(super) enum Command {
    Edit(Action),
    Pick(Picker),
    Size(Geometry),
    Exit,
}
