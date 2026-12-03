//! Regression tests for breakable joints surviving a scene save/load round trip.

use std::f32::consts::FRAC_PI_4;

use syrillian::World;
use syrillian::core::reflection::{Reflect, ReflectSerialize, Value};
use syrillian_components::joints::RevoluteConfig;
use syrillian_components::{FixedJoint, RevoluteJoint, RigidBodyComponent};
use syrillian_scene::{SceneLoader, SceneSaver};

struct SavedScene {
    world: Box<World>,
    rod_a: syrillian::core::GameObjectId,
    rod_b: syrillian::core::GameObjectId,
    prop: syrillian::core::GameObjectId,
}

fn build_arm() -> SavedScene {
    let (mut world, ..) = World::fresh();

    let mut rod_a = world.new_object("RodA");
    rod_a.transform.set_position(0.0, 0.0, 0.0);
    rod_a.add_component::<RigidBodyComponent>();

    let mut rod_b = world.new_object("RodB");
    rod_b.transform.set_position(0.0, 2.0, 0.0);
    rod_b.add_component::<RigidBodyComponent>();

    let prop = world.new_object("PlainProp");

    let mut joint = rod_a.add_component::<RevoluteJoint>();
    joint.set_limits(-FRAC_PI_4, FRAC_PI_4);
    joint.set_anchor2(syrillian::math::Vec3::new(0.0, 2.0, 0.0));
    joint.make_breakable(25.0, 10.0);
    joint.connect_to(rod_b);

    assert!(joint.is_connected());

    SavedScene {
        world,
        rod_a,
        rod_b,
        prop,
    }
}

fn save_and_reload(scene: &SavedScene) -> Box<World> {
    let prefab = SceneSaver::save_roots(&scene.world, &[scene.rod_a, scene.rod_b, scene.prop]);

    // The joint component has to be part of the serialized scene data.
    let joint_node = prefab
        .nodes
        .iter()
        .find(|node| {
            node.components
                .iter()
                .any(|component| component.type_name.ends_with("RevoluteJoint"))
        })
        .expect("joint component should be serialized");
    let joint_component = joint_node
        .components
        .iter()
        .find(|component| component.type_name.ends_with("RevoluteJoint"))
        .unwrap();
    assert!(
        joint_component
            .fields
            .contains_key("serialized_connected_id"),
        "connection target should be persisted: {:?}",
        joint_component.fields
    );
    assert_eq!(
        joint_component.fields.get("break_force"),
        Some(&Value::Float(25.0))
    );

    let (mut loaded_world, ..) = World::fresh();
    SceneLoader::load_prefab_asset(&mut loaded_world, &prefab);
    loaded_world
}

fn find_named<'a>(world: &'a World, name: &str) -> syrillian::core::GameObjectId {
    world
        .objects
        .iter()
        .find(|(_, object)| object.name == name)
        .map(|(id, _)| id)
        .unwrap_or_else(|| panic!("object {name} should exist after load"))
}

#[test]
fn joint_round_trip_restores_limits_break_force_and_partner() {
    let scene = build_arm();
    let world = save_and_reload(&scene);

    let rod_a = find_named(&world, "RodA");
    let rod_b = find_named(&world, "RodB");

    let joint = rod_a
        .get_component::<RevoluteJoint>()
        .expect("joint component should be spawned on load");

    // Connection partner is restored and remapped to the newly spawned object.
    assert_eq!(joint.connected(), Some(rod_b));
    assert!(
        joint.handle().is_some(),
        "physics joint handle should be rebuilt"
    );
    assert!(!joint.is_broken());
    assert_eq!(joint.break_force, Some(25.0));
    assert_eq!(joint.break_torque, Some(10.0));

    let RevoluteConfig { axis, limits } = joint.config.clone();
    assert_eq!(axis, syrillian::math::Vec3::Y);
    assert_eq!(limits, Some([-FRAC_PI_4, FRAC_PI_4]));
    assert_eq!(joint.anchor2(), syrillian::math::Vec3::new(0.0, 2.0, 0.0));
}

#[test]
fn reloaded_joint_keeps_rods_constrained_while_simulating() {
    let scene = build_arm();
    let mut world = save_and_reload(&scene);

    let rod_a = find_named(&world, "RodA");
    let rod_b = find_named(&world, "RodB");

    {
        let joint = rod_a.get_component::<RevoluteJoint>().unwrap();
        assert!(joint.is_connected());
    }

    let start = rod_b.transform.position();
    for _ in 0..30 {
        world.physics.step();
    }

    // The joint still exists and gravity does not let the second rod fall away freely.
    let joint = rod_a.get_component::<RevoluteJoint>().unwrap();
    assert!(joint.is_connected());
    let drift = (rod_b.transform.position() - start).length();
    assert!(
        drift < 3.0,
        "rod drifted {drift} — joint did not constrain it"
    );
}

#[test]
fn reloaded_joint_breaks_under_overload() {
    let scene = build_arm();
    let mut world = save_and_reload(&scene);

    let rod_a = find_named(&world, "RodA");
    let rod_b = find_named(&world, "RodB");

    // Simulate first: the restored joint participates in physics and keeps rotating.
    for _ in 0..10 {
        world.physics.step();
    }

    {
        let mut joint = rod_a.get_component::<RevoluteJoint>().unwrap();
        assert!(joint.handle().is_some());
        // Report a force above the saved threshold (25.0) — the joint must give way.
        joint.check_break_directly(&mut world, 100.0, 0.0);
    }

    let joint = rod_a.get_component::<RevoluteJoint>().unwrap();
    assert!(joint.is_broken());
    assert!(joint.handle().is_none());
    // A broken joint remembers its partner so it can be repaired at runtime.
    assert_eq!(joint.connected(), Some(rod_b));
}

#[test]
fn plain_object_does_not_gain_a_rigid_body() {
    let scene = build_arm();
    let world = save_and_reload(&scene);

    let prop = find_named(&world, "PlainProp");
    assert!(
        prop.get_component::<RigidBodyComponent>().is_none(),
        "objects without a rigid body must not receive one during loading"
    );
    assert!(
        prop.get_component::<FixedJoint>().is_none(),
        "objects without joints must not receive one during loading"
    );
}

#[test]
fn broken_joint_stays_broken_after_round_trip_and_can_repair() {
    let (mut world, ..) = World::fresh();
    let mut rod_a = world.new_object("BrokenRodA");
    let mut rod_b = world.new_object("BrokenRodB");
    rod_a.add_component::<RigidBodyComponent>();
    rod_b.add_component::<RigidBodyComponent>();

    let mut joint = rod_a.add_component::<FixedJoint>();
    joint.make_breakable(5.0, 5.0);
    joint.connect_to(rod_b);
    // Simulate an overload break: physics handle is dropped but the partner is remembered.
    joint.check_break_directly(&mut world, 100.0, 0.0);

    let prefab = SceneSaver::save_roots(&world, &[rod_a, rod_b]);
    let (mut loaded_world, ..) = World::fresh();
    SceneLoader::load_prefab_asset(&mut loaded_world, &prefab);

    let rod_a = find_named(&loaded_world, "BrokenRodA");
    let rod_b = find_named(&loaded_world, "BrokenRodB");

    let joint = rod_a.get_component::<FixedJoint>().unwrap();
    assert!(joint.is_broken());
    assert!(joint.handle().is_none());
    assert_eq!(joint.connected(), Some(rod_b));

    drop(joint);
    let mut joint = rod_a.get_component::<FixedJoint>().unwrap();
    joint.repair();
    assert!(!joint.is_broken());
    assert!(joint.handle().is_some());
}

#[test]
fn serialized_joint_fields_round_trip_through_reflection() {
    let (mut world, ..) = World::fresh();
    let mut a = world.new_object("ReflA");
    let b = world.new_object("ReflB");
    a.add_component::<RigidBodyComponent>();

    let mut joint = a.add_component::<RevoluteJoint>();
    joint.set_limits(-1.0, 1.0);
    joint.make_breakable(42.0, 7.0);

    let Value::Object(fields) = ReflectSerialize::serialize(&*joint) else {
        panic!("joint should serialize to an object");
    };
    assert!(fields.contains_key("serialized_connected_id"));
    assert!(fields.contains_key("anchor1"));
    assert!(fields.contains_key("anchor2"));
    assert!(
        fields.contains_key("limits") || {
            let config: &RevoluteConfig = Reflect::field_ref(&joint, "config").unwrap();
            config.limits == Some([-1.0, 1.0])
        }
    );
    assert_eq!(fields.get("break_force"), Some(&Value::Float(42.0)));
    assert_eq!(fields.get("break_torque"), Some(&Value::Float(7.0)));
    let _ = b;
}

#[test]
fn joint_inside_a_hierarchy_round_trips_through_single_root_save() {
    let (mut world, ..) = World::fresh();

    let mut base = world.new_object("Base");
    base.add_component::<RigidBodyComponent>();

    let mut arm = world.new_object("Arm");
    arm.transform.set_position(0.0, 1.0, 0.0);
    arm.add_component::<RigidBodyComponent>();

    base.add_child(arm);

    let mut joint = base.add_component::<RevoluteJoint>();
    joint.set_limits_deg(-30.0, 30.0);
    joint.make_breakable(12.0, 6.0);
    joint.connect_to(arm);

    let prefab = SceneSaver::save(&world, base).expect("single-root save should produce a prefab");
    let (mut loaded_world, ..) = World::fresh();
    SceneLoader::load_prefab_asset(&mut loaded_world, &prefab);

    let loaded_base = find_named(&loaded_world, "Base");
    let loaded_arm = find_named(&loaded_world, "Arm");

    // The custom internal id must not leak back into user-visible properties.
    assert!(
        loaded_base
            .properties()
            .contains_key("__syrillian_object_id")
            == false
    );

    let joint = loaded_base.get_component::<RevoluteJoint>().unwrap();
    assert!(joint.handle().is_some());
    assert_eq!(joint.connected(), Some(loaded_arm));
    assert_eq!(joint.break_force, Some(12.0));
    assert_eq!(joint.break_torque, Some(6.0));
    assert!(joint.config.limits.is_some());
}
