// SPDX-License-Identifier: MPL-2.0
// Adapted from Teamy Git 5aca4fd9b77b2b5408a4fe699c3a5087cbf7bc51, teamy-git-raster.
use super::SoftwarePainter;
use eframe::egui::epaint::ClippedPrimitive;
use eframe::egui::epaint::Color32;
use eframe::egui::epaint::ColorImage;
use eframe::egui::epaint::ImageDelta;
use eframe::egui::epaint::Mesh;
use eframe::egui::epaint::Primitive;
use eframe::egui::epaint::Rect;
use eframe::egui::epaint::TextureId;
use eframe::egui::epaint::pos2;
use eframe::egui::epaint::textures::TextureOptions;

fn painter() -> SoftwarePainter {
    let mut painter = SoftwarePainter::default();
    painter
        .update(vec![(
            TextureId::default(),
            ImageDelta::full(
                ColorImage::filled([2, 2], Color32::WHITE),
                TextureOptions::LINEAR,
            ),
        )])
        .unwrap();
    painter
}

fn job(mesh: Mesh, clip_rect: Rect) -> ClippedPrimitive {
    ClippedPrimitive {
        clip_rect,
        primitive: Primitive::Mesh(mesh),
    }
}

#[test]
fn no_gap_or_double_blend_across_shared_diagonal_in_either_direction() {
    let painter = painter();
    for reverse in [false, true] {
        let mut mesh = Mesh::default();
        let area = Rect::from_min_max(pos2(-1., -1.), pos2(7., 7.));
        let color = Color32::from_white_alpha(159);
        mesh.add_colored_rect(area, Color32::BLUE);
        mesh.add_colored_rect(area, color);
        if reverse {
            for triangle in mesh.indices.as_chunks_mut::<3>().0 {
                triangle.swap(0, 1);
            }
        }
        let rect = Rect::from_min_max(pos2(1.2, 1.4), pos2(4.8, 5.));
        let image = painter.paint([6, 6], &[job(mesh, rect)]).unwrap();
        for (i, pixel) in image.pixels.into_iter().enumerate() {
            let inside = (1..5).contains(&(i % 6)) && (1..5).contains(&(i / 6));
            assert_eq!(
                pixel,
                if inside {
                    Color32::BLUE.blend(color)
                } else {
                    Color32::TRANSPARENT
                }
            );
        }
    }
}

#[test]
fn sampled_glyph_atlas_updates_are_applied_at_texel_centers_and_freed() {
    let mut painter = painter();
    let id = TextureId::default();
    let mut mesh = Mesh::default();
    let rect = Rect::from_min_max(pos2(0., 0.), pos2(2., 2.));
    mesh.add_rect_with_uv(
        rect,
        Rect::from_min_max(pos2(0., 0.), pos2(1., 1.)),
        Color32::WHITE,
    );
    let jobs = [job(mesh, Rect::EVERYTHING)];
    let patch = |offset| {
        vec![(
            id,
            ImageDelta::partial(
                offset,
                ColorImage::new([1, 2], vec![Color32::GREEN, Color32::RED]),
                TextureOptions::LINEAR,
            ),
        )]
    };
    painter.update(patch([1, 0])).unwrap();
    assert_eq!(
        painter.paint([2, 2], &jobs).unwrap().pixels,
        [Color32::WHITE, Color32::GREEN, Color32::WHITE, Color32::RED]
    );
    let _ = painter.update(patch([0, 1])).unwrap_err();
    painter.free(&[id]);
    let _ = painter.paint([2, 2], &jobs).unwrap_err();
    let _ = painter.update(patch([0, 0])).unwrap_err();
}

#[test]
fn fractional_sampling_multiplies_premultiplied_color_and_respects_limits() {
    let mut painter = painter();
    painter
        .update(vec![(
            TextureId::default(),
            ImageDelta::full(
                ColorImage::new([2, 1], vec![Color32::BLACK, Color32::WHITE]),
                TextureOptions::LINEAR,
            ),
        )])
        .unwrap();
    let mut mesh = Mesh::default();
    mesh.add_rect_with_uv(
        Rect::from_min_max(pos2(0., 0.), pos2(1., 1.)),
        Rect::from_min_max(pos2(0., 0.), pos2(1., 1.)),
        Color32::RED,
    );
    let image = painter
        .paint([1, 1], &[job(mesh, Rect::EVERYTHING)])
        .unwrap();
    assert_eq!(image.pixels, [Color32::from_rgb(128, 0, 0)]);
    let _ = painter.paint([65535, 65535], &[]).unwrap_err();
    let _ = painter.paint([0, 10], &[]).unwrap_err();
}

#[test]
fn translucent_backdrops_include_the_application_clear_color() {
    let clear = Color32::from_rgba_unmultiplied(12, 12, 12, 180);
    let painter = SoftwarePainter::with_clear_color(clear.to_normalized_gamma_f32());
    assert_eq!(painter.paint([1, 1], &[]).unwrap().pixels, [clear]);
}

#[test]
fn png_keeps_opaque_storage_and_unmultiplies_translucent_pixels() {
    assert!(super::convert_alpha(&[Color32::RED, Color32::BLUE]).is_none());
    let pixels: Vec<_> = (0..=255)
        .map(|alpha| Color32::from_rgba_unmultiplied(37, 79, 206, alpha))
        .collect();
    let expected: Vec<_> = pixels.iter().map(Color32::to_srgba_unmultiplied).collect();
    assert_eq!(super::convert_alpha(&pixels).unwrap(), expected);
}
