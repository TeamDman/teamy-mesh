use super::frame::Frame;
use eframe::egui::ColorImage;
use eframe::egui::Context;
use eframe::egui::TextureHandle;
use eframe::egui::TextureOptions;
use std::sync::Arc;

/// Reuse the uploaded atlas until the owner replaces the corresponding CPU image.
#[derive(Default)]
pub(super) struct Images {
    pub input: Option<TextureHandle>,
    pub conditioning: Option<TextureHandle>,
    pub model: Option<TextureHandle>,
    pub peer: Option<TextureHandle>,
    pub maps: [Option<TextureHandle>; 2],
}
impl Images {
    pub(super) fn sync(&mut self, ctx: &Context, old: Option<&Frame>, current: &Frame) {
        let apply = |name: &str,
                     handle: &mut Option<TextureHandle>,
                     previous: Option<&Arc<ColorImage>>,
                     new: Option<&Arc<ColorImage>>| {
            match new {
                None => *handle = None,
                Some(image) if previous.is_none_or(|p| !Arc::ptr_eq(p, image)) => {
                    if let Some(t) = handle {
                        t.set(Arc::clone(image), TextureOptions::LINEAR);
                    } else {
                        *handle =
                            Some(ctx.load_texture(name, Arc::clone(image), TextureOptions::LINEAR));
                    }
                }
                Some(_) => {}
            }
        };
        apply(
            "input",
            &mut self.input,
            old.and_then(|o| o.input.as_ref()),
            current.input.as_ref(),
        );
        apply(
            "conditioning",
            &mut self.conditioning,
            old.and_then(|o| o.conditioning.as_ref()),
            current.conditioning.as_ref(),
        );
        apply(
            "viewport",
            &mut self.model,
            old.and_then(|o| o.model.as_ref()),
            current.model.as_ref(),
        );
        apply(
            "comparison",
            &mut self.peer,
            old.and_then(|o| o.peer.as_ref()),
            current.peer.as_ref(),
        );
        for i in 0..2 {
            apply(
                "material",
                &mut self.maps[i],
                old.and_then(|o| o.maps[i].as_ref()),
                current.maps[i].as_ref(),
            );
        }
    }
}
