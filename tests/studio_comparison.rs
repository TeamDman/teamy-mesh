use eyre::Result;
use std::fs;
use std::process::Command;
use teamy_cancellation::CancellationToken;
use teamy_mesh::preview::ComparisonPreview;
use teamy_mesh::sdk::Client;
use teamy_mesh::studio::Action;
use teamy_mesh::studio::Compare;
use teamy_mesh::studio::ControlMode;
use teamy_mesh::studio::Page;
use teamy_mesh::studio::Resource;
use tempfile::tempdir;

#[path = "support/tetrahedron.rs"]
mod tetrahedron;

#[test]
fn saved_comparison_pins_a_revision_and_survives_its_tab_closing() -> Result<()> {
    CancellationToken::new().with_scope(|scope| -> Result<()> {
        let root = tempdir()?;
        let client = Client::at(root.path())?;
        let first = root.path().join("one.glb");
        let second = root.path().join("two.glb");
        fs::write(&first, tetrahedron::mesh(1))?;
        fs::write(&second, tetrahedron::mesh(2))?;
        let open = |path| -> Result<_> { Ok(Action::Open(Resource::paths(None, Some(path))?)) };
        let second_tab = client
            .edit_studio(open(second.clone())?, Some(0), &scope)?
            .studio
            .current()
            .id
            .clone();
        let _ = client.edit_studio(open(first.clone())?, Some(1), &scope)?;
        let selection = Action::Compare(Compare {
            tab: Some(second_tab.clone()),
            ..Compare::default()
        });
        let chosen = client.edit_studio(selection, Some(2), &scope)?;
        assert_eq!(chosen.studio.current().page, Page::Compare);
        let _ = client.edit_studio(Action::CloseTab(second_tab), Some(3), &scope)?;
        let change = |split| {
            Action::Compare(Compare {
                split: Some(split),
                ..Compare::default()
            })
        };
        let _ = client.edit_studio(change(27), Some(4), &scope)?;
        let saved = client.saved_studio()?;
        let peer = saved.current().displayed_comparison().expect("comparison");
        assert_eq!((peer.triangles, peer.split), (8, 27));
        assert_eq!(peer.open(&client, &scope)?.inspect(&scope)?.triangles, 8);
        let _ = client
            .edit_studio(change(88), Some(4), &scope)
            .expect_err("stale");
        let _ = client
            .edit_studio(change(101), Some(5), &scope)
            .expect_err("invalid split");
        assert_eq!(client.saved_studio()?, saved);
        fs::write(&second, tetrahedron::mesh(1))?;
        let _ = peer
            .open(&client, &scope)
            .expect_err("changed external file");
        let clear = Action::Compare(Compare {
            clear: true,
            ..Compare::default()
        });
        let current = client.edit_studio(clear, Some(5), &scope)?;
        assert_eq!(current.studio.current().page, Page::Viewport);
        assert!(current.studio.current().comparison.is_none());
        assert_eq!(
            current.studio.current().resource,
            Resource::paths(None, Some(first))?
        );
        Ok(())
    })
}

#[test]
fn cli_split_limits_and_unchanged_preview_destination() -> Result<()> {
    let dir = tempdir()?;
    let path = dir.path().join("example.glb");
    fs::write(&path, tetrahedron::mesh(1))?;
    let render = |percent: &str, file: &str| {
        Command::new(env!("CARGO_BIN_EXE_teamy-mesh"))
            .args(["--output-format", "json", "preview", "--glb"])
            .arg(&path)
            .arg("--compare")
            .arg(&path)
            .args([
                "--width", "57", "--height", "64", "--split", percent, "--output",
            ])
            .arg(dir.path().join(file))
            .output()
    };
    for (percent, name) in [("0", "a.png"), ("100", "b.png")] {
        let invocation = render(percent, name)?;
        assert!(
            invocation.status.success(),
            "{}",
            String::from_utf8_lossy(&invocation.stderr)
        );
        let preview: ComparisonPreview = facet_json::from_slice(&invocation.stdout)?;
        assert_eq!(preview.split.to_string(), percent);
        assert_eq!(preview.comparison.different_pixels, 0);
        assert_eq!(preview.comparison.silhouette_iou, Some(1.0));
        assert!(preview.comparison.shared_pixels > 0);
    }
    let left = fs::read(dir.path().join("a.png"))?;
    assert_eq!(left, fs::read(dir.path().join("b.png"))?);
    assert!(!render("25", "a.png")?.status.success());
    assert_eq!(left, fs::read(dir.path().join("a.png"))?);
    assert!(!render("101", "bad.png")?.status.success());
    assert!(!dir.path().join("bad.png").exists());
    Ok(())
}

#[test]
fn antialiased_preview_reports_fractional_coverage_and_obeys_sample_limits() -> Result<()> {
    use teamy_mesh::preview::Samples;
    let dir = tempdir()?;
    let path = dir.path().join("example.glb");
    fs::write(&path, tetrahedron::mesh(1))?;
    let output = dir.path().join("edges.png");
    let render = |width: &str, samples: &str| {
        Command::new(env!("CARGO_BIN_EXE_teamy-mesh"))
            .args(["--output-format", "json", "preview", "--glb"])
            .arg(&path)
            .arg("--compare")
            .arg(&path)
            .args([
                "--width",
                width,
                "--height",
                "71",
                "--samples",
                samples,
                "--output",
            ])
            .arg(&output)
            .output()
    };
    assert!(!render("4097", "four")?.status.success());
    assert!(!render("100", "eight")?.status.success());
    assert!(!output.exists());
    let invocation = render("93", "four")?;
    assert!(
        invocation.status.success(),
        "{}",
        String::from_utf8_lossy(&invocation.stderr)
    );
    let preview: ComparisonPreview = facet_json::from_slice(&invocation.stdout)?;
    assert_eq!(preview.camera.samples, Samples::Four);
    assert_eq!(preview.comparison.different_pixels, 0);
    let image = image::load_from_memory(&fs::read(&output)?)?.to_rgba8();
    assert_eq!(image.dimensions(), (93, 71));
    assert!(image.pixels().any(|p| matches!(p[3], 64 | 128 | 191)));
    assert!(
        image
            .pixels()
            .all(|p| matches!(p[3], 0 | 64 | 128 | 191 | 255))
    );
    Ok(())
}

#[test]
fn controls_are_tab_scoped_and_keep_settings_and_history() -> Result<()> {
    CancellationToken::new().with_scope(|scope| -> Result<()> {
        let root = tempdir()?;
        let client = Client::at(root.path())?;
        let state = client.edit_studio(Action::Navigate(Page::Input), Some(0), &scope)?;
        let mut expected = state.studio.current().clone();
        assert_eq!(expected.controls, ControlMode::Basic);
        expected.controls = ControlMode::Advanced;
        let advanced =
            client.edit_studio(Action::Controls(ControlMode::Advanced), Some(1), &scope)?;
        assert_eq!(advanced.studio.current(), &expected);
        let second = client.edit_studio(Action::New, Some(2), &scope)?;
        assert_eq!(second.studio.current().controls, ControlMode::Basic);
        let reopened = Client::at(root.path())?;
        let first = reopened.edit_studio(Action::Select(expected.id.clone()), Some(3), &scope)?;
        assert_eq!(first.studio.current(), &expected);
        let _ = reopened
            .edit_studio(Action::Controls(ControlMode::Basic), Some(3), &scope)
            .expect_err("stale");
        let _ = reopened.edit_studio(Action::Controls(ControlMode::Basic), Some(4), &scope)?;
        expected.controls = ControlMode::Basic;
        assert_eq!(reopened.saved_studio()?.current(), &expected);
        Ok(())
    })
}

#[test]
fn saved_pair_is_checked_before_the_tab_is_updated() -> Result<()> {
    CancellationToken::new().with_scope(|scope| -> Result<()> {
        let root = tempdir()?;
        let client = Client::at(root.path())?;
        let first = root.path().join("duplicate.glb");
        let second = root.path().join("single.glb");
        fs::write(&first, tetrahedron::mesh(2))?;
        fs::write(&second, tetrahedron::mesh(1))?;
        let open = |path| -> Result<_> { Ok(Action::Open(Resource::paths(None, Some(path))?)) };
        let _ = client.edit_studio(open(first)?, Some(0), &scope)?;
        let state = client.edit_studio(Action::Pair([0, 4]), Some(1), &scope)?;
        assert_eq!(state.studio.current().pair, Some([0, 4]));
        assert_eq!(state.studio.current().page, Page::Overlaps);
        for ids in [[0, 0], [1, 8], [0, 2]] {
            let _ = client
                .edit_studio(Action::Pair(ids), Some(2), &scope)
                .expect_err("invalid overlap");
        }
        assert_eq!(client.saved_studio()?.current().pair, Some([0, 4]));
        let opened = client.edit_studio(open(second)?, Some(2), &scope)?;
        assert!(opened.studio.current().pair.is_none());
        let _ = client.edit_studio(
            Action::Select(state.studio.current().id.clone()),
            Some(3),
            &scope,
        )?;
        let cleared = client.edit_studio(Action::ClearPair, Some(4), &scope)?;
        assert!(cleared.studio.current().pair.is_none());
        assert_eq!(cleared.studio.current().page, Page::Overlaps);
        Ok(())
    })
}
