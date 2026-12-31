use crate::asset::ExportPart;
use crate::studio::Action;
use crate::studio::Compare;
use crate::studio::ConfigChange;
use crate::studio::CutoutChange;
use crate::studio::ExportTarget;
use crate::studio::Resource;
use rfd::FileDialog;

#[derive(Debug, Clone, Copy)]
pub(super) enum Picker {
    Image,
    Cutout,
    SaveCutout,
    Glb,
    Compare,
    Folder,
    Weights,
    KandinskyRoot,
    Dino,
    Save(ExportPart),
}
impl Picker {
    pub(super) fn select(self) -> Option<Action> {
        let dialog = FileDialog::new();
        match self {
            Self::Cutout => dialog
                .set_title("Choose a PNG with a solid background")
                .add_filter("PNG image", &["png"])
                .pick_file()
                .map(|image| {
                    Action::Cutout(CutoutChange {
                        image: Some(image),
                        ..CutoutChange::default()
                    })
                }),
            Self::SaveCutout => dialog
                .set_title("Save a new transparent PNG")
                .add_filter("PNG image", &["png"])
                .set_file_name("cutout.png")
                .save_file()
                .map(|output| {
                    Action::Cutout(CutoutChange {
                        output: Some(output),
                        ..CutoutChange::default()
                    })
                }),
            Self::Image => dialog
                .set_title("Choose a transparent PNG")
                .add_filter("PNG image", &["png"])
                .pick_file()
                .map(Action::Image),
            Self::Glb => dialog
                .set_title("Inspect textured GLB")
                .add_filter("3D model", &["glb"])
                .pick_file()
                .map(|path| {
                    Action::Open(Resource {
                        glb: Some(path),
                        ..Resource::default()
                    })
                }),
            Self::Compare => dialog
                .set_title("Compare a second textured GLB")
                .add_filter("3D model", &["glb"])
                .pick_file()
                .map(|path| {
                    Action::Compare(Compare {
                        glb: Some(path),
                        ..Compare::default()
                    })
                }),
            Self::KandinskyRoot => dialog
                .set_title(
                    "Choose the Kandinsky3D cache with encoder, geometry and texture folders",
                )
                .pick_folder()
                .map(|p| Action::Configure(ConfigChange::KandinskyRoot(p))),
            Self::Weights => dialog
                .set_title("Choose the TRELLIS.2 weight folder")
                .pick_folder()
                .map(|path| Action::Configure(ConfigChange::Weights(path))),
            Self::Dino => dialog
                .set_title("Choose licensed DINOv3 ViT-L/16 weights")
                .add_filter("Safetensors", &["safetensors"])
                .pick_file()
                .map(|path| Action::Configure(ConfigChange::Dino(path))),
            Self::Folder => dialog
                .set_title("Choose output folder")
                .pick_folder()
                .map(Action::Folder),
            Self::Save(part) => {
                let (name, extension) = match part {
                    ExportPart::Model => ("model.glb", "glb"),
                    ExportPart::Indexed => ("indexed.glb", "glb"),
                    ExportPart::BaseColor => ("base-color.png", "png"),
                    ExportPart::MetallicRoughness => ("metallic-roughness.png", "png"),
                };
                dialog
                    .add_filter(extension, &[extension])
                    .set_file_name(name)
                    .save_file()
                    .map(|output| Action::Export(ExportTarget { output, part }))
            }
        }
    }
}
