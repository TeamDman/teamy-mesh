//! The same six corners and nine edges appear in the studio and Windows icon.
pub const CORNERS: [(f32, f32); 6] = [
    (-11., -5.),
    (0., -12.),
    (11., -5.),
    (11., 6.),
    (0., 12.),
    (-11., 6.),
];
pub const EDGES: [(usize, usize); 9] = [
    (0, 1),
    (1, 2),
    (2, 3),
    (3, 4),
    (4, 5),
    (5, 0),
    (0, 4),
    (2, 4),
    (0, 2),
];
