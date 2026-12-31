use super::Asset;
use super::ExportPart;
use super::ExportReceipt;
use super::pack_glb;
use eyre::Result;
use std::fs;
use std::str;
use teamy_cancellation::CancellationToken;

const POINTS: [[f32; 3]; 4] = [[0.; 3], [1., 0., 0.], [0., 1., 0.], [0., 0., 1.]];
const TETRA: [[u32; 3]; 4] = [[0, 2, 1], [0, 1, 3], [0, 3, 2], [1, 2, 3]];

#[test]
fn bare_surface_round_trip_has_no_display_resources_in_the_export() -> Result<()> {
    CancellationToken::new().with_scope(|scope| {
        let data = Asset::encode_geometry(&POINTS, &TETRA, &scope)?;
        let asset = Asset::decode(&data, &scope)?;
        let details = asset.inspect(&scope)?;
        assert_eq!(
            (
                details.triangles,
                details.welded_vertices,
                details.components
            ),
            (4, 4, 1)
        );
        assert!(details.review.is_empty(), "{:?}", details.review);
        assert!(
            !asset.has_material()
                && details.embedded_maps.is_empty()
                && !details.supports_indexing()
        );
        let tmp = tempfile::tempdir()?;
        let src = tmp.path().join("src.glb");
        let dst = tmp.path().join("export.glb");
        fs::write(&src, &data)?;
        for part in [
            ExportPart::BaseColor,
            ExportPart::MetallicRoughness,
            ExportPart::Indexed,
        ] {
            let _ =
                ExportReceipt::export(&src, &dst, part, &scope).expect_err("Reject invalid input");
            assert!(!dst.exists());
        }
        ExportReceipt::export(&src, &dst, ExportPart::Model, &scope)?;
        assert_eq!(fs::read(dst)?, data);
        Ok(())
    })
}

#[test]
fn only_a_single_identity_parent_is_supported_for_a_bare_mesh() -> Result<()> {
    CancellationToken::new().with_scope(|scope| {
        let data = Asset::encode_geometry(&POINTS, &TETRA, &scope)?;
        let n = usize::try_from(u32::from_le_bytes(data[12..16].try_into()?))?;
        let json = str::from_utf8(&data[20..20 + n])?.trim_end();
        let data = &data[28 + n..];
        for (node, ok) in [
            (r#"{"children":[1]},{"mesh":0}"#, true),
            (
                r#"{"children":[1],"translation":[1,2,3]},{"mesh":0}"#,
                false,
            ),
            (r#"{"children":[0]},{"mesh":0}"#, false),
            (r#"{"children":[1]},{"mesh":0,"scale":[1,2,1]}"#, false),
            (r#"{"children":[1]},{"mesh":0},{"mesh":0}"#, false),
        ] {
            let header = json.replace(r#"{"mesh":0}"#, node);
            let bytes = pack_glb(header.into_bytes(), data, &scope)?;
            assert_eq!(Asset::decode(&bytes, &scope).is_ok(), ok, "{node}");
        }
        let mixed = json.replace(r#""mode":4"#, r#""mode":4,"material":0"#);
        let _ = Asset::decode(&pack_glb(mixed.into_bytes(), data, &scope)?, &scope)
            .expect_err("Reject invalid input");
        let _ = Asset::encode_geometry(&POINTS, &[[0, 4, 1]], &scope)
            .expect_err("Reject invalid input");
        let _ = Asset::encode_geometry(&[[f32::NAN; 3]; 4], &TETRA, &scope)
            .expect_err("Reject invalid input");
        Ok(())
    })
}
