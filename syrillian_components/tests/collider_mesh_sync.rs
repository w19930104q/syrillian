use std::sync::Arc;

use syrillian::World;
use syrillian::assets::mesh::static_mesh_data::{RawVertexBuffers, VertexBufferExt};
use syrillian::assets::store::StoreType;
use syrillian::assets::{HMesh, Mesh};
use syrillian::math::Vec3;
use syrillian::physics::rapier3d::prelude::*;
use syrillian_components::{Collider3D, FixedJoint, MeshRenderer, RigidBodyComponent};

fn box_mesh(world: &World, half: f32) -> HMesh {
    let h = half;
    let positions = vec![
        Vec3::new(-h, -h, -h),
        Vec3::new(h, -h, -h),
        Vec3::new(h, h, -h),
        Vec3::new(-h, h, -h),
        Vec3::new(-h, -h, h),
        Vec3::new(h, -h, h),
        Vec3::new(h, h, h),
        Vec3::new(-h, h, h),
    ];
    #[rustfmt::skip]
    let indices = vec![
        0, 2, 1, 0, 3, 2, // -z
        4, 5, 6, 4, 6, 7, // +z
        0, 1, 5, 0, 5, 4, // -y
        3, 7, 6, 3, 6, 2, // +y
        1, 2, 6, 1, 6, 5, // +x
        0, 4, 7, 0, 7, 3, // -x
    ];
    let data = RawVertexBuffers::from_positions(positions, Some(indices));
    Mesh::builder()
        .data(Arc::new(data))
        .build()
        .store(world)
}

fn collider_half_extent(collider: &Collider3D) -> Vec3 {
    let aabb = collider
        .collider()
        .expect("collider should exist in the physics world")
        .shared_shape()
        .compute_local_aabb();
    Vec3::new(aabb.maxs.x, aabb.maxs.y, aabb.maxs.z)
}

fn assert_half_extent(collider: &Collider3D, expected: f32) {
    let actual = collider_half_extent(collider);
    assert!(
        (actual - Vec3::splat(expected)).length() < 1e-4,
        "collider half extents should be {expected}, but were {actual}"
    );
}

fn run_fixed_updates(world: &mut World, iterations: u32) {
    for _ in 0..iterations {
        world.physics.current_timepoint -= world.physics.timestep;
    }
    world.fixed_update();
}

#[test]
fn mesh_switch_updates_collider_shape_without_disturbing_physics() {
    let (mut world, ..) = World::fresh();

    let small = box_mesh(&world, 0.5);
    let big = box_mesh(&world, 1.0);
    let bigger = box_mesh(&world, 1.5);

    // A rig that gets scaled while the character keeps moving
    let mut rig = world.new_object("Rig");

    // The character: visible model + mesh-backed collider + rigid body
    let mut character = world.new_object("Character");
    let mut renderer = character.add_component::<MeshRenderer>();
    renderer.set_mesh(small);
    let mut collider = character.add_component::<Collider3D>();
    collider.use_mesh();
    let mut body = character.add_component::<RigidBodyComponent>();
    body.body_mut()
        .unwrap()
        .set_linvel(Vector::new(2.0, 0.0, 0.0), true);

    rig.add_child(character);
    rig.transform.set_scale(2.0);

    // A second weapon that is never switched; it must not be affected
    let mut other = world.new_object("OtherWeapon");
    let mut other_renderer = other.add_component::<MeshRenderer>();
    other_renderer.set_mesh(small);
    let mut other_collider = other.add_component::<Collider3D>();
    other_collider.use_mesh();

    // A joint that was connected and is now broken off
    let mut anchor = world.new_object("Anchor");
    anchor.add_component::<RigidBodyComponent>();
    let mut joint = character.add_component::<FixedJoint>();
    joint.connect_to(anchor);
    joint.disconnect(&mut world);
    joint.broken = true;

    // Let physics run so the collider links to the rigid body and the
    // parent scale propagates into the collider shape
    run_fixed_updates(&mut world, 1);
    assert_half_extent(&collider, 1.0); // small (0.5) * rig scale (2.0)

    let pos_before = body.body().unwrap().translation();
    let vel_before = body.body().unwrap().linvel();

    // Switch the weapon twice in a row; each switch must re-shape the collider
    renderer.set_mesh(big);
    assert_half_extent(&collider, 2.0); // big (1.0) * rig scale (2.0)

    renderer.set_mesh(bigger);
    assert_half_extent(&collider, 3.0); // bigger (1.5) * rig scale (2.0)

    // Switching must not teleport the body or change its velocity
    assert_eq!(body.body().unwrap().translation(), pos_before);
    assert_eq!(body.body().unwrap().linvel(), vel_before);

    // The broken joint stays broken and disconnected
    assert!(joint.is_broken());
    assert!(!joint.is_connected());
    assert!(joint.handle().is_none());

    // The other weapon's renderer and collider are untouched
    assert_eq!(other_renderer.mesh(), small);
    assert_half_extent(&other_collider, 0.5);

    // Keep simulating: the character keeps sliding and the shape stays synced
    run_fixed_updates(&mut world, 5);

    let dt = world.physics.timestep.as_secs_f32();
    let pos_after = body.body().unwrap().translation();
    let expected_x = pos_before.x + vel_before.x * dt * 5.0;
    assert!(
        (pos_after.x - expected_x).abs() < 0.02,
        "character should keep sliding to x={expected_x}, but is at x={}",
        pos_after.x
    );
    assert!((body.body().unwrap().linvel().x - 2.0).abs() < 1e-4);

    assert_half_extent(&collider, 3.0);
    assert!(joint.is_broken());
    assert!(!joint.is_connected());
    assert_half_extent(&other_collider, 0.5);
}

#[test]
fn cuboid_collider_is_not_affected_by_mesh_switch() {
    let (mut world, ..) = World::fresh();

    let small = box_mesh(&world, 0.5);
    let big = box_mesh(&world, 1.0);

    let mut obj = world.new_object("Cuboid");
    let mut renderer = obj.add_component::<MeshRenderer>();
    renderer.set_mesh(small);
    let collider = obj.add_component::<Collider3D>();

    // Default collider is a cuboid; switching the render mesh must not
    // turn it into a mesh collider
    renderer.set_mesh(big);

    let aabb = collider
        .collider()
        .unwrap()
        .shared_shape()
        .compute_local_aabb();
    assert!((aabb.maxs.x - 0.5).abs() < 1e-4);
    assert!(
        collider
            .collider()
            .unwrap()
            .shared_shape()
            .as_cuboid()
            .is_some()
    );
}
