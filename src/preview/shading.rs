use crate::asset::add;
use crate::asset::dot;
use crate::asset::normalize;
use arbitrary::Arbitrary;
use facet::Facet;
use std::f32::consts::PI;

#[derive(Clone, Copy, Debug, Facet, Arbitrary, PartialEq, Eq, Default)]
#[facet(rename_all = "kebab-case")]
#[repr(u8)]
pub enum Shading {
    /// Base color, metallic-roughness map and three studio lights.
    #[default]
    Studio,
    /// Original reference inspection light.
    Diffuse,
    /// Unlit atlas color.
    Albedo,
    /// Solid matte surface.
    Clay,
    /// Camera-space normals.
    Normals,
    /// Wire edges over a muted model.
    Wireframe,
}

impl Shading {
    #[expect(
        clippy::cast_possible_truncation,
        clippy::cast_sign_loss,
        reason = "Explicitly clamped 8-bit display samples"
    )]
    pub(super) fn shade(
        self,
        rgb: [u8; 3],
        packed: [u8; 3],
        normal: [f32; 3],
        factors: [f64; 2],
        edge: f32,
    ) -> [u8; 3] {
        let light = dot(normal, [-0.42, -0.62, 0.66]).max(0.);
        let byte = |v: f32| v.clamp(0., 255.) as u8;
        match self {
            Self::Albedo => rgb,
            Self::Normals => normal.map(|x| byte(127.5 * (x + 1.))),
            Self::Diffuse => rgb.map(|b| byte(f32::from(b) * (0.56 + 0.51 * light))),
            Self::Clay => [223., 217., 206.].map(|c| byte(c * (0.33 + 0.73 * light))),
            Self::Wireframe => {
                if edge < 0.55 {
                    [73, 218, 201]
                } else {
                    [43., 59., 80.].map(|c| byte(c * (0.45 + 0.65 * light)))
                }
            }
            Self::Studio => {
                let albedo = rgb.map(|v| {
                    let x = f32::from(v) / 255.;
                    if x <= 0.04045 {
                        x / 12.92
                    } else {
                        ((x + 0.055) / 1.055).powf(2.4)
                    }
                });
                let rough = (f32::from(packed[1]) * (factors[0] / 255.) as f32).max(0.10);
                let metal = f32::from(packed[2]) * (factors[1] / 255.) as f32;
                let ndv = normal[2].clamp(0.01, 1.);
                let f0 = albedo.map(|v| 0.04 * (1. - metal) + v * metal);
                let mut color = [0.; 3];
                for i in 0..3 {
                    color[i] = (0.36 - 0.10 * normal[1]) * albedo[i] * (1. - metal) + 0.32 * f0[i];
                }
                let a2 = rough.powi(4);
                let k = (rough + 1.).powi(2) / 8.;
                for (dir, energy) in [
                    ([-0.5, -0.65, 0.8], 2.2),
                    ([0.83, -0.2, 0.4], 0.65),
                    ([0.2, -0.6, -0.85], 1.3),
                ] {
                    let l = normalize(dir);
                    let h = normalize(add(l, [0., 0., 1.]));
                    let ndh = dot(normal, h).clamp(0., 1.);
                    let ndl = dot(normal, l).clamp(0., 1.);
                    let d = a2 / (PI * (ndh.powi(2) * (a2 - 1.) + 1.).powi(2));
                    let spec = d / (4. * (ndv * (1. - k) + k) * (ndl * (1. - k) + k));
                    for i in 0..3 {
                        let fresnel = f0[i] + (1. - f0[i]) * (1. - h[2]).powi(5);
                        color[i] += ((1. - fresnel) * (1. - metal) * albedo[i] / PI
                            + spec * fresnel)
                            * ndl
                            * energy;
                    }
                }
                color.map(|x| {
                    let s = if x <= 0.003_130_8 {
                        x * 12.92
                    } else {
                        1.055 * x.powf(1. / 2.4) - 0.055
                    };
                    byte((255. * s).round_ties_even())
                })
            }
        }
    }
}
