use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{SystemTime, UNIX_EPOCH};

use syrillian::World;
use syrillian::assets::HMesh;
use syrillian::core::GameObjectId;
use syrillian_components::MeshRenderer;
use syrillian_scene::SceneLoader;

static TEMP_COUNTER: AtomicU64 = AtomicU64::new(0);

#[derive(Debug)]
struct MeshSignature {
    object_name: String,
    mesh_id: u32,
    vertex_count: usize,
    min_x: f32,
    max_x: f32,
}

fn temporary_root(test_name: &str) -> PathBuf {
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .expect("system time should be after epoch")
        .as_nanos();
    let sequence = TEMP_COUNTER.fetch_add(1, Ordering::SeqCst);
    let root = std::env::temp_dir().join(format!(
        "syrillian-dlc-{test_name}-{}-{nanos}-{sequence}",
        std::process::id()
    ));
    fs::create_dir_all(&root).expect("create temporary DLC root");
    root
}

fn write_named_hero_package(
    root: &Path,
    package_name: &str,
    node_name: &str,
    x_positions: [f32; 3],
) -> PathBuf {
    let source_dir = root.join(format!("{package_name}-source"));
    fs::create_dir_all(&source_dir).expect("create DLC source directory");

    let points = [
        (x_positions[0], 0.0_f32, 0.0_f32),
        (x_positions[1], 0.0_f32, 0.0_f32),
        (x_positions[2], 1.0_f32, 0.0_f32),
    ];
    let mut buffer = Vec::with_capacity(points.len() * 3 * size_of::<f32>());
    for (x, y, z) in points {
        for value in [x, y, z] {
            buffer.extend_from_slice(&value.to_le_bytes());
        }
    }
    let byte_length = buffer.len();
    fs::write(source_dir.join("hero.bin"), buffer).expect("write hero.bin");

    let min_x = x_positions.into_iter().fold(f32::INFINITY, f32::min);
    let max_x = x_positions.into_iter().fold(f32::NEG_INFINITY, f32::max);
    let gltf = format!(
        r#"{{
  "asset": {{ "version": "2.0", "generator": "syrillian-dlc-test" }},
  "scene": 0,
  "scenes": [{{ "nodes": [0] }}],
  "nodes": [{{ "name": "{node_name}", "mesh": 0 }}],
  "meshes": [{{
    "name": "hero",
    "primitives": [{{
      "attributes": {{ "POSITION": 0 }},
      "mode": 4
    }}]
  }}],
  "buffers": [{{ "uri": "hero.bin", "byteLength": {byte_length} }}],
  "bufferViews": [{{
    "buffer": 0,
    "byteOffset": 0,
    "byteLength": {byte_length},
    "target": 34962
  }}],
  "accessors": [{{
    "bufferView": 0,
    "componentType": 5126,
    "count": 3,
    "type": "VEC3",
    "min": [{min_x}, 0.0, 0.0],
    "max": [{max_x}, 1.0, 0.0]
  }}]
}}"#
    );
    fs::write(source_dir.join("hero.gltf"), gltf).expect("write hero.gltf");

    let package_path = root.join(format!("{package_name}.sya"));
    let packer = env!("CARGO_BIN_EXE_sypack");
    let output = Command::new(packer)
        .args([
            "package",
            "--input",
            source_dir.to_str().expect("source path is UTF-8"),
            "--output",
            package_path.to_str().expect("package path is UTF-8"),
        ])
        .output()
        .expect("run sypack");
    assert!(
        output.status.success(),
        "sypack failed for {package_name}:\nstdout: {}\nstderr: {}",
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr)
    );
    assert!(
        package_path.exists(),
        "sypack should create {}",
        package_path.display()
    );
    package_path
}

fn mesh_signature(world: &World, root: GameObjectId) -> Option<MeshSignature> {
    let mut stack = vec![root];
    while let Some(object_id) = stack.pop() {
        let object = world.get_object(object_id)?;
        if let Some(renderer) = object.get_component::<MeshRenderer>() {
            let mesh_handle = renderer.mesh();
            let mesh = world.assets.meshes.try_get(mesh_handle)?;
            let positions = &mesh.data.positions;
            let min_x = positions
                .iter()
                .map(|position| position.x)
                .fold(f32::INFINITY, f32::min);
            let max_x = positions
                .iter()
                .map(|position| position.x)
                .fold(f32::NEG_INFINITY, f32::max);
            return Some(MeshSignature {
                object_name: object.name.clone(),
                mesh_id: mesh_handle.id(),
                vertex_count: positions.len(),
                min_x,
                max_x,
            });
        }
        stack.extend(object.children().iter().copied());
    }
    None
}

fn assert_car_signature(signature: &MeshSignature) {
    assert_eq!(signature.object_name, "A_Car");
    assert_eq!(signature.vertex_count, 3);
    assert!(
        signature.min_x > 9.0 && signature.max_x < 12.0,
        "A car geometry should remain at x=10..11, got {signature:?}"
    );
    assert_ne!(
        signature.mesh_id,
        HMesh::UNIT_CUBE.id(),
        "A level must use its packaged car mesh rather than the cube placeholder"
    );
}

fn assert_wheel_signature(signature: &MeshSignature) {
    assert_eq!(signature.object_name, "B_Wheel");
    assert_eq!(signature.vertex_count, 3);
    assert!(
        signature.min_x > -3.0 && signature.max_x < 0.0,
        "B wheel geometry should remain at x=-2..-1, got {signature:?}"
    );
    assert_ne!(
        signature.mesh_id,
        HMesh::UNIT_CUBE.id(),
        "B level must use its packaged wheel mesh rather than the cube placeholder"
    );
}

#[test]
fn two_dlc_packages_with_same_hero_path_resolve_independently_and_survive_unmount() {
    let root = temporary_root("shared-hero");
    let package_a =
        write_named_hero_package(&root, "dlc_a", "A_Car", [10.0_f32, 11.0_f32, 10.5_f32]);
    let package_b =
        write_named_hero_package(&root, "dlc_b", "B_Wheel", [-2.0_f32, -1.0_f32, -1.5_f32]);

    let (mut world, _render_rx, _event_rx, _assets_rx, _pick_tx, _hit_rect_tx) = World::fresh();

    let mount_a = world.assets.mount_package(&package_a).expect("mount DLC A");
    let mount_b = world.assets.mount_package(&package_b).expect("mount DLC B");
    assert_eq!(mount_a.name(), "dlc_a");
    assert_eq!(mount_b.name(), "dlc_b");
    assert_ne!(mount_a.id(), mount_b.id());
    assert_eq!(world.assets.package_mounts().len(), 2);

    let root_a = SceneLoader::load_prefab_from_package(world.as_mut(), &mount_a, "hero.gltf")
        .expect("open A level through package A");
    let signature_a =
        mesh_signature(&world, root_a).expect("A level should contain its car mesh renderer");
    assert_car_signature(&signature_a);

    let root_b = SceneLoader::load_prefab_from_package(world.as_mut(), &mount_b, "hero.gltf")
        .expect("open B level through package B");
    let signature_b =
        mesh_signature(&world, root_b).expect("B level should contain its wheel mesh renderer");
    assert_wheel_signature(&signature_b);

    // The qualified legacy-style loader must also pin nested references to the
    // package named in the path instead of using the latest global mount.
    let root_a_qualified =
        SceneLoader::load_prefab_by_path(world.as_mut(), "package://dlc_a/hero.gltf")
            .expect("open A through a package-qualified path");
    let signature_a_qualified = mesh_signature(&world, root_a_qualified)
        .expect("qualified A level should contain its car mesh renderer");
    assert_car_signature(&signature_a_qualified);

    let root_a_bare_prefix = SceneLoader::load_prefab_by_path(world.as_mut(), "dlc_a/hero.gltf")
        .expect("bare package-name prefix should select package A when its path exists");
    let signature_a_bare_prefix = mesh_signature(&world, root_a_bare_prefix)
        .expect("bare prefix A level should contain its car mesh renderer");
    assert_car_signature(&signature_a_bare_prefix);

    let signature_a_before_unmount = mesh_signature(&world, root_a)
        .expect("A object should remain inspectable before B unmount");
    assert_eq!(signature_a_before_unmount.mesh_id, signature_a.mesh_id);

    mount_b.unmount().expect("unmount DLC B");
    assert_eq!(world.assets.package_mounts().len(), 1);
    assert!(
        world.assets.package_mount_by_name("dlc_b").is_none(),
        "B package handle should be removed from the index"
    );
    assert!(
        !world
            .assets
            .unhook_package(&package_b)
            .expect("repeated B unmount should report false rather than error"),
        "unmounting an already removed package returns false"
    );

    let signature_a_after_unmount = mesh_signature(&world, root_a)
        .expect("already instantiated A car must keep its renderer after B unmount");
    assert_eq!(
        signature_a_after_unmount.mesh_id, signature_a.mesh_id,
        "A renderer must keep the decoded mesh handle it was instantiated with"
    );
    assert_car_signature(&signature_a_after_unmount);

    let root_a_after_b_unmount = SceneLoader::load_prefab_by_path(world.as_mut(), "hero.gltf")
        .expect("legacy path should resolve back to remaining package A after B unmount");
    let signature_a_legacy = mesh_signature(&world, root_a_after_b_unmount)
        .expect("A should load through the rebuilt compatibility index");
    assert_car_signature(&signature_a_legacy);

    let _ = fs::remove_dir_all(&root);
}

#[test]
fn single_package_still_uses_original_unqualified_path() {
    let root = temporary_root("single-legacy");
    let package = write_named_hero_package(
        &root,
        "legacy_dlc",
        "Legacy_Car",
        [4.0_f32, 5.0_f32, 4.5_f32],
    );

    let (mut world, _render_rx, _event_rx, _assets_rx, _pick_tx, _hit_rect_tx) = World::fresh();

    assert!(
        world
            .assets
            .hook_package(&package)
            .expect("mount the only package"),
        "first mount should report newly mounted"
    );
    assert!(
        !world
            .assets
            .hook_package(&package)
            .expect("duplicate mount should not error"),
        "duplicate mount should report false"
    );

    let root_id = SceneLoader::load_prefab_by_path(world.as_mut(), "hero.gltf")
        .expect("existing one-package project should keep loading by original path");
    let signature =
        mesh_signature(&world, root_id).expect("legacy package should instantiate its hero mesh");

    assert_eq!(signature.object_name, "Legacy_Car");
    assert_eq!(signature.vertex_count, 3);
    assert!(
        signature.min_x > 3.0 && signature.max_x < 6.0,
        "legacy geometry should remain unchanged, got {signature:?}"
    );
    assert_ne!(signature.mesh_id, HMesh::UNIT_CUBE.id());

    let _ = fs::remove_dir_all(&root);
}
