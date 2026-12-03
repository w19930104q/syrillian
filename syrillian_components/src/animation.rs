// TODO: refactor

use crate::SkeletalComponent;
use std::collections::hash_map::Entry;
use std::collections::{HashMap, HashSet};
use syrillian::Reflect;
use syrillian::World;
use syrillian::assets::AnimationClip;
use syrillian::components::Component;
use syrillian::core::GameObjectId;
use syrillian::math::{Quat, Vec3};
use syrillian::reflect::Value;
use syrillian::tracing::warn;

const DEFAULT_CROSSFADE_DURATION: f32 = 0.2;
const LAYER_REMOVE_EPSILON: f32 = 1e-3;

impl AnimationComponent {
    pub const SOURCE_NODE_INDEX_PROPERTY: &'static str = "__syrillian_source_node_index";
}

#[derive(Debug, Default, Clone)]
pub struct ClipIndex {
    pub by_name: HashMap<String, usize>,
}

impl ClipIndex {
    pub fn new(clip: &AnimationClip) -> Self {
        let mut by_name = HashMap::new();
        for (i, ch) in clip.channels.iter().enumerate() {
            by_name.insert(ch.target_name.clone(), i);
        }
        Self { by_name }
    }
}

#[derive(Debug, Clone, Copy)]
pub enum Binding {
    Transform(GameObjectId),
    Bone { skel: GameObjectId, idx: usize },
}

#[derive(Debug, Clone)]
pub struct ChannelBinding {
    /// Index into clip.channels
    pub ch_index: usize,
    pub target: Binding,
}

#[derive(Debug, Clone)]
pub struct Playback {
    pub clip_index: usize,
    pub time: f32,
    pub speed: f32,
    pub weight: f32,
    pub looping: bool,
}

impl Default for Playback {
    fn default() -> Self {
        Self {
            clip_index: 0,
            time: 0.0,
            speed: 1.0,
            weight: 1.0,
            looping: true,
        }
    }
}

#[derive(Debug, Clone)]
struct ActiveLayer {
    clip_index: usize,
    time: f32,
    speed: f32,
    looping: bool,
    weight: f32,
    target_weight: f32,
    fade_rate: f32,
}

impl ActiveLayer {
    fn new_immediate(
        clip_index: usize,
        looping: bool,
        speed: f32,
        start_weight: f32,
        target_weight: f32,
    ) -> Self {
        Self {
            clip_index,
            time: 0.0,
            speed,
            looping,
            weight: start_weight.clamp(0.0, 1.0),
            target_weight: target_weight.clamp(0.0, 1.0),
            fade_rate: 0.0,
        }
    }

    fn set_fade_target(&mut self, target_weight: f32, duration: f32) {
        self.target_weight = target_weight.clamp(0.0, 1.0);

        if duration <= 0.0 {
            self.weight = self.target_weight;
            self.fade_rate = 0.0;
            return;
        }

        self.fade_rate = (self.target_weight - self.weight) / duration;
    }

    fn step_weight(&mut self, dt: f32) {
        if self.fade_rate == 0.0 {
            return;
        }

        self.weight = (self.weight + self.fade_rate * dt).clamp(0.0, 1.0);

        let reached_target = (self.fade_rate > 0.0 && self.weight >= self.target_weight)
            || (self.fade_rate < 0.0 && self.weight <= self.target_weight);
        if reached_target {
            self.weight = self.target_weight;
            self.fade_rate = 0.0;
        }
    }
}

#[derive(Default, Reflect)]
#[reflect(default)]
pub struct AnimationComponent {
    // Multiple clips (by name)
    clips: Vec<AnimationClip>,
    clip_indices: Vec<ClipIndex>,

    // Active layered playback stack
    #[dont_reflect]
    layers: Vec<ActiveLayer>,

    #[dont_reflect]
    node_identity_map: HashMap<u32, GameObjectId>,

    bindings: Vec<Vec<ChannelBinding>>,
}

/// Position, Rotation, Scale
type SkeletonLocals = (Vec3, Quat, Vec3);

#[derive(Debug, Copy, Clone, Default)]
struct Vec3Accumulator {
    sum: Vec3,
    weight_sum: f32,
}

impl Vec3Accumulator {
    fn add(&mut self, value: Vec3, weight: f32) {
        if weight <= 0.0 {
            return;
        }
        self.sum += value * weight;
        self.weight_sum += weight;
    }

    fn mixed(&self) -> Option<Vec3> {
        (self.weight_sum > LAYER_REMOVE_EPSILON).then_some(self.sum / self.weight_sum)
    }

    fn blend_weight(&self) -> f32 {
        self.weight_sum.clamp(0.0, 1.0)
    }
}

#[derive(Debug, Copy, Clone, Default)]
struct QuatAccumulator {
    sum_x: f32,
    sum_y: f32,
    sum_z: f32,
    sum_w: f32,
    weight_sum: f32,
    reference: Option<Quat>,
}

impl QuatAccumulator {
    fn add(&mut self, value: Quat, weight: f32) {
        if weight <= 0.0 {
            return;
        }

        let mut q = value.normalize();
        if let Some(reference) = self.reference {
            if reference.dot(q) < 0.0 {
                q = Quat::from_xyzw(-q.x, -q.y, -q.z, -q.w);
            }
        } else {
            self.reference = Some(q);
        }

        self.sum_x += q.x * weight;
        self.sum_y += q.y * weight;
        self.sum_z += q.z * weight;
        self.sum_w += q.w * weight;
        self.weight_sum += weight;
    }

    fn mixed(&self) -> Option<Quat> {
        if self.weight_sum <= LAYER_REMOVE_EPSILON {
            return None;
        }

        let inv = 1.0 / self.weight_sum;
        let q = Quat::from_xyzw(
            self.sum_x * inv,
            self.sum_y * inv,
            self.sum_z * inv,
            self.sum_w * inv,
        );

        if q.length_squared() <= f32::EPSILON {
            self.reference
        } else {
            Some(q.normalize())
        }
    }

    fn blend_weight(&self) -> f32 {
        self.weight_sum.clamp(0.0, 1.0)
    }
}

#[derive(Debug, Copy, Clone, Default)]
struct PoseAccumulator {
    translation: Vec3Accumulator,
    rotation: QuatAccumulator,
    scale: Vec3Accumulator,
}

impl Component for AnimationComponent {
    fn update(&mut self, world: &mut World) {
        if self.layers.is_empty() || self.clips.is_empty() {
            return;
        }

        let dt = world.delta_time().as_secs_f32();
        self.advance_layers(dt);
        self.prune_layers();
        if self.layers.is_empty() {
            return;
        }

        self.evaluate_and_apply_layers();
    }
}

impl AnimationComponent {
    pub fn set_clips(&mut self, clips: Vec<AnimationClip>) {
        let clip_indices = clips.iter().map(ClipIndex::new).collect();
        self.clips = clips;
        self.clip_indices = clip_indices;
        self.resolve_bindings();
        self.layers.clear();
    }

    pub fn set_node_identity_map(&mut self, node_identity_map: HashMap<u32, GameObjectId>) {
        self.node_identity_map = node_identity_map;
        self.resolve_bindings();
    }

    fn source_node_index(go: GameObjectId) -> Option<u32> {
        match go.property(Self::SOURCE_NODE_INDEX_PROPERTY)? {
            Value::UInt(value) => Some(*value),
            Value::BigUInt(value) => Some(*value as u32),
            _ => None,
        }
    }

    pub fn resolve_bindings(&mut self) {
        self.bindings.clear();
        self.bindings.reserve(self.clips.len());

        let mut named_nodes = HashMap::<String, Vec<GameObjectId>>::new();
        let mut nodes_by_identity = HashMap::<u32, GameObjectId>::new();
        collect_subtree_targets(
            self.parent(),
            &mut named_nodes,
            &mut nodes_by_identity,
        );

        let mut named_bones = HashMap::<String, Vec<(GameObjectId, usize)>>::new();
        let mut bones_by_identity = HashMap::<u32, (GameObjectId, usize)>::new();
        let mut stack = vec![self.parent()];
        while let Some(go) = stack.pop() {
            if let Some(skel) = go.get_component::<SkeletalComponent>() {
                let bones = skel.bones();
                for (i, name) in bones.names.iter().enumerate() {
                    named_bones
                        .entry(name.clone())
                        .or_default()
                        .push((go, i));

                    if let Some(source_node_index) = bones.source_node_indices.get(i).copied() {
                        bones_by_identity.insert(source_node_index, (go, i));
                    }
                }
            }
            for c in go.children().iter().copied() {
                stack.push(c);
            }
        }

        for clip in self.clips.iter() {
            let mut binds = Vec::<ChannelBinding>::with_capacity(clip.channels.len());
            for (ch_index, ch) in clip.channels.iter().enumerate() {
                let mut resolved = false;

                if let Some(source_node_index) = ch.source_node_index {
                    if let Some((skel_go, i)) = bones_by_identity.get(&source_node_index).copied()
                    {
                        binds.push(ChannelBinding {
                            ch_index,
                            target: Binding::Bone {
                                skel: skel_go,
                                idx: i,
                            },
                        });
                        resolved = true;
                    }

                    if let Some(go) = self
                        .node_identity_map
                        .get(&source_node_index)
                        .copied()
                        .or_else(|| nodes_by_identity.get(&source_node_index).copied())
                    {
                        binds.push(ChannelBinding {
                            ch_index,
                            target: Binding::Transform(go),
                        });
                        resolved = true;
                    }

                }

                if !resolved && ch.source_node_index.is_none() {
                    if let Some(bones) = named_bones.get(&ch.target_name) {
                        for (skel_go, i) in bones.iter().copied() {
                            binds.push(ChannelBinding {
                                ch_index,
                                target: Binding::Bone {
                                    skel: skel_go,
                                    idx: i,
                                },
                            });
                        }
                        resolved = true;
                    }

                    if let Some(nodes) = named_nodes.get(&ch.target_name) {
                        for &go in nodes {
                            binds.push(ChannelBinding {
                                ch_index,
                                target: Binding::Transform(go),
                            });
                        }
                        resolved = true;
                    }

                    if !resolved {
                        warn!(
                            "No valid animation binding found for channel {}",
                            ch.target_name
                        );
                    }
                }

                if !resolved {
                    if let Some(source_node_index) = ch.source_node_index {
                        warn!(
                            "No valid animation binding found for channel {} (source node {})",
                            ch.target_name, source_node_index
                        );
                    }
                }
            }
            self.bindings.push(binds);
        }
    }

    pub fn play_by_name(&mut self, name: &str, looping: bool, speed: f32, weight: f32) {
        let Some(index) = self.find_clip_index_by_name(name) else {
            warn!("No clip \"{name}\" found in {}", self.parent().name);
            return;
        };

        self.play_index(index, looping, speed, weight);
    }

    pub fn play_index(&mut self, index: usize, looping: bool, speed: f32, weight: f32) {
        self.play_indices(&[index], looping, speed, weight);
    }

    pub fn play_indices(&mut self, indices: &[usize], looping: bool, speed: f32, weight: f32) {
        let target_weight = weight.clamp(0.0, 1.0);
        self.layers.clear();
        if target_weight <= 0.0 {
            return;
        }

        let mut seen = HashSet::new();
        for &index in indices {
            if index >= self.clips.len() {
                warn!("No clip #{index} found in {}", self.parent().name);
                continue;
            }
            if !seen.insert(index) {
                continue;
            }

            self.layers.push(ActiveLayer::new_immediate(
                index,
                looping,
                speed,
                target_weight,
                target_weight,
            ));
        }
    }

    pub fn crossfade_by_name(
        &mut self,
        name: &str,
        duration: f32,
        looping: bool,
        speed: f32,
        target_weight: f32,
    ) -> bool {
        let Some(index) = self.find_clip_index_by_name(name) else {
            warn!("No clip \"{name}\" found in {}", self.parent().name);
            return false;
        };

        self.crossfade_index(index, duration, looping, speed, target_weight)
    }

    pub fn crossfade_index(
        &mut self,
        index: usize,
        duration: f32,
        looping: bool,
        speed: f32,
        target_weight: f32,
    ) -> bool {
        if index >= self.clips.len() {
            warn!("No clip #{index} found in {}", self.parent().name);
            return false;
        }

        let target_weight = target_weight.clamp(0.0, 1.0);
        if duration <= 0.0 {
            self.layers.clear();
            if target_weight > 0.0 {
                self.layers.push(ActiveLayer::new_immediate(
                    index,
                    looping,
                    speed,
                    target_weight,
                    target_weight,
                ));
            }
            return true;
        }

        for layer in &mut self.layers {
            layer.set_fade_target(0.0, duration);
        }

        if target_weight > 0.0 {
            let mut incoming = ActiveLayer::new_immediate(index, looping, speed, 0.0, 0.0);
            incoming.set_fade_target(target_weight, duration);
            self.layers.push(incoming);
        }

        self.prune_layers();
        true
    }

    pub fn crossfade_by_name_default(
        &mut self,
        name: &str,
        looping: bool,
        speed: f32,
        target_weight: f32,
    ) -> bool {
        self.crossfade_by_name(
            name,
            DEFAULT_CROSSFADE_DURATION,
            looping,
            speed,
            target_weight,
        )
    }

    pub fn crossfade_index_default(
        &mut self,
        index: usize,
        looping: bool,
        speed: f32,
        target_weight: f32,
    ) -> bool {
        self.crossfade_index(
            index,
            DEFAULT_CROSSFADE_DURATION,
            looping,
            speed,
            target_weight,
        )
    }

    pub fn find_clip_index_by_name(&self, name: &str) -> Option<usize> {
        self.clips.iter().position(|c| c.name == name)
    }

    fn advance_layers(&mut self, dt: f32) {
        for layer in &mut self.layers {
            layer.time += dt * layer.speed;
            let clip = &self.clips[layer.clip_index];
            if clip.duration > 0.0 {
                if layer.looping {
                    layer.time = layer.time.rem_euclid(clip.duration);
                } else if layer.time > clip.duration {
                    layer.time = clip.duration;
                } else if layer.time < 0.0 {
                    layer.time = 0.0;
                }
            } else {
                layer.time = 0.0;
            }

            layer.step_weight(dt);
        }
    }

    fn prune_layers(&mut self) {
        self.layers.retain(|layer| {
            layer.weight > LAYER_REMOVE_EPSILON || layer.target_weight > LAYER_REMOVE_EPSILON
        });
    }

    fn ensure_pose_accumulator(
        skel_go: GameObjectId,
        locals: &mut HashMap<GameObjectId, Vec<PoseAccumulator>>,
    ) -> Option<&mut Vec<PoseAccumulator>> {
        if !skel_go.exists() {
            return None;
        }

        match locals.entry(skel_go) {
            Entry::Occupied(o) => Some(o.into_mut()),
            Entry::Vacant(e) => {
                let skel = skel_go.get_component::<SkeletalComponent>()?;
                Some(e.insert(vec![PoseAccumulator::default(); skel.bone_count()]))
            }
        }
    }

    fn evaluate_and_apply_layers(&mut self) {
        let mut skel_locals: HashMap<GameObjectId, Vec<PoseAccumulator>> = HashMap::new();
        let mut transform_locals: HashMap<GameObjectId, PoseAccumulator> = HashMap::new();

        for layer in self
            .layers
            .iter()
            .filter(|layer| layer.weight > LAYER_REMOVE_EPSILON)
        {
            let clip = &self.clips[layer.clip_index];
            let binds = &self.bindings[layer.clip_index];
            let weight = layer.weight;
            let time = layer.time;

            for b in binds {
                let ch = &clip.channels[b.ch_index];
                let (t, r, s) = ch.keys.sample(time);

                match b.target {
                    Binding::Transform(go) => {
                        if !go.exists() {
                            warn!("Animation game object was not found");
                            continue;
                        }

                        let pose = transform_locals.entry(go).or_default();
                        if let Some(t) = t {
                            pose.translation.add(t, weight);
                        }
                        if let Some(r) = r {
                            pose.rotation.add(r, weight);
                        }
                        if let Some(s) = s {
                            pose.scale.add(s, weight);
                        }
                    }
                    Binding::Bone { skel, idx } => {
                        if let Some(locals) = Self::ensure_pose_accumulator(skel, &mut skel_locals)
                        {
                            if idx >= locals.len() {
                                warn!("Binding bone index {idx} is out of range");
                                continue;
                            }

                            let pose = &mut locals[idx];
                            if let Some(t) = t {
                                pose.translation.add(t, weight);
                            }
                            if let Some(r) = r {
                                pose.rotation.add(r, weight);
                            }
                            if let Some(s) = s {
                                pose.scale.add(s, weight);
                            }
                        } else {
                            warn!("Binding bone not found");
                        }
                    }
                }
            }
        }

        for (mut go, pose) in transform_locals {
            if !go.exists() {
                warn!("Animation game object was not found");
                continue;
            }

            let tr = &mut go.transform;
            if let Some(t) = pose.translation.mixed() {
                tr.set_local_position_vec(
                    tr.local_position().lerp(t, pose.translation.blend_weight()),
                );
            }
            if let Some(r) = pose.rotation.mixed() {
                tr.set_local_rotation(tr.local_rotation().slerp(r, pose.rotation.blend_weight()));
            }
            if let Some(s) = pose.scale.mixed() {
                tr.set_nonuniform_local_scale(tr.local_scale().lerp(s, pose.scale.blend_weight()));
            }
        }

        for (skel_go, accum) in skel_locals {
            let Some(mut skel) = skel_go.get_component::<SkeletalComponent>() else {
                warn!("Skeleton not found on supposed Bone Channel Binding");
                continue;
            };

            let bones = skel.bones();
            let mut locals: Vec<SkeletonLocals> = Vec::with_capacity(bones.len());
            for (i, bind_local) in bones.bind_local.iter().enumerate() {
                let (bind_scale, bind_rotation, bind_translation) =
                    bind_local.to_scale_rotation_translation();
                let pose = accum.get(i).copied().unwrap_or_default();

                let translation = pose.translation.mixed().map_or(bind_translation, |t| {
                    bind_translation.lerp(t, pose.translation.blend_weight())
                });
                let rotation = pose.rotation.mixed().map_or(bind_rotation, |r| {
                    bind_rotation.slerp(r, pose.rotation.blend_weight())
                });
                let scale = pose.scale.mixed().map_or(bind_scale, |s| {
                    bind_scale.lerp(s, pose.scale.blend_weight())
                });

                locals.push((translation, rotation, scale));
            }

            skel.set_local_pose_trs(&locals);
        }
    }

    pub fn clips(&self) -> &[AnimationClip] {
        &self.clips
    }
}

fn collect_subtree_targets(
    root: GameObjectId,
    named: &mut HashMap<String, Vec<GameObjectId>>,
    by_identity: &mut HashMap<u32, GameObjectId>,
) {
    named.entry(root.name.clone()).or_default().push(root);
    if let Some(source_node_index) = AnimationComponent::source_node_index(root) {
        by_identity.insert(source_node_index, root);
    }
    for child in root.children().iter().copied() {
        collect_subtree_targets(child, named, by_identity);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use syrillian::assets::{AnimationChannel, AnimationClip, TransformKeys};

    fn translation_clip(
        name: &str,
        target_name: &str,
        source_node_index: Option<u32>,
    ) -> AnimationClip {
        AnimationClip {
            name: name.to_string(),
            duration: 1.0,
            channels: vec![AnimationChannel {
                target_name: target_name.to_string(),
                source_node_index,
                keys: TransformKeys::keyed_translation(&[0.0], &[[1.0, 2.0, 3.0]]),
            }],
        }
    }

    #[test]
    fn source_node_identity_binds_only_matching_duplicate_node() {
        let (mut world, ..) = World::fresh();
        let mut root = world.new_object("root");
        let mut front = world.new_object("轮子");
        let mut rear = world.new_object("轮子");
        front.add_property(
            AnimationComponent::SOURCE_NODE_INDEX_PROPERTY,
            Value::BigUInt(10),
        );
        rear.add_property(
            AnimationComponent::SOURCE_NODE_INDEX_PROPERTY,
            Value::BigUInt(11),
        );
        root.add_child(front);
        root.add_child(rear);

        let mut animation = root.add_component::<AnimationComponent>();
        animation.set_clips(vec![translation_clip("front", "轮子", Some(10))]);
        animation.play_index(0, true, 0.0, 1.0);
        animation.update(world.as_mut());

        assert_eq!(front.transform.local_position(), Vec3::new(1.0, 2.0, 3.0));
        assert_eq!(rear.transform.local_position(), Vec3::ZERO);
    }

    #[test]
    fn legacy_named_clip_keeps_broadcast_binding() {
        let (mut world, ..) = World::fresh();
        let mut root = world.new_object("root");
        let first = world.new_object("轮子");
        let second = world.new_object("轮子");
        root.add_child(first);
        root.add_child(second);

        let mut animation = root.add_component::<AnimationComponent>();
        animation.set_clips(vec![translation_clip("legacy", "轮子", None)]);
        animation.play_index(0, true, 0.0, 1.0);
        animation.update(world.as_mut());

        let expected = Vec3::new(1.0, 2.0, 3.0);
        assert_eq!(first.transform.local_position(), expected);
        assert_eq!(second.transform.local_position(), expected);
    }

    #[test]
    fn source_identity_does_not_fall_back_to_duplicate_names() {
        let (mut world, ..) = World::fresh();
        let mut root = world.new_object("root");
        let mut front = world.new_object("轮子");
        let mut rear = world.new_object("轮子");
        front.add_property(
            AnimationComponent::SOURCE_NODE_INDEX_PROPERTY,
            Value::BigUInt(10),
        );
        rear.add_property(
            AnimationComponent::SOURCE_NODE_INDEX_PROPERTY,
            Value::BigUInt(11),
        );
        root.add_child(front);
        root.add_child(rear);

        let mut animation = root.add_component::<AnimationComponent>();
        animation.set_clips(vec![translation_clip("missing", "轮子", Some(99))]);
        animation.play_index(0, true, 0.0, 1.0);
        animation.update(world.as_mut());

        assert_eq!(front.transform.local_position(), Vec3::ZERO);
        assert_eq!(rear.transform.local_position(), Vec3::ZERO);
    }

    #[test]
    fn source_node_identity_binds_only_matching_bone_in_duplicate_skeletons() {
        use syrillian::assets::mesh::static_mesh_data::{
            RawSkinningVertexBuffers, RawVertexBuffers,
        };
        use syrillian::assets::{Bones, SkinnedMesh};
        use syrillian::math::Mat4;

        fn duplicate_bones(source_node_index: u32) -> Bones {
            Bones {
                names: vec!["轮子".to_string()],
                source_node_indices: vec![source_node_index],
                parents: vec![None],
                children: vec![vec![]],
                roots: vec![0],
                inverse_bind: vec![Mat4::IDENTITY],
                bind_global: vec![Mat4::IDENTITY],
                bind_local: vec![Mat4::IDENTITY],
                ..Default::default()
            }
        }

        let (mut world, ..) = World::fresh();
        let mut root = world.new_object("vehicle");
        let mut front_skeleton = world.new_object("front_skeleton");
        let mut rear_skeleton = world.new_object("rear_skeleton");

        let data = std::sync::Arc::new(RawVertexBuffers::from_positions(
            vec![Vec3::ZERO, Vec3::ZERO, Vec3::ZERO],
            None,
        ));
        let skinning_data = std::sync::Arc::new(RawSkinningVertexBuffers::default());
        let front_mesh = SkinnedMesh::builder()
            .data(data.clone())
            .skinning_data(skinning_data.clone())
            .bones(duplicate_bones(10))
            .build();
        let rear_mesh = SkinnedMesh::builder()
            .data(data)
            .skinning_data(skinning_data)
            .bones(duplicate_bones(11))
            .build();

        let front_handle = world.assets.skinned_meshes.add(front_mesh);
        let rear_handle = world.assets.skinned_meshes.add(rear_mesh);
        front_skeleton
            .add_component::<crate::SkinnedMeshRenderer>()
            .change_mesh(front_handle, None);
        let mut front_skel = front_skeleton.add_component::<SkeletalComponent>();
        rear_skeleton
            .add_component::<crate::SkinnedMeshRenderer>()
            .change_mesh(rear_handle, None);
        let mut rear_skel = rear_skeleton.add_component::<SkeletalComponent>();

        root.add_child(front_skeleton);
        root.add_child(rear_skeleton);

        let mut animation = root.add_component::<AnimationComponent>();
        animation.set_clips(vec![translation_clip("front_wheel", "轮子", Some(10))]);
        animation.play_index(0, true, 0.0, 1.0);
        animation.update(world.as_mut());

        assert!(front_skel.update_palette());
        assert!(!rear_skel.update_palette());
        assert_ne!(front_skel.palette()[0], Mat4::IDENTITY);
        assert_eq!(
            front_skel.palette()[0].to_scale_rotation_translation().2,
            Vec3::new(1.0, 2.0, 3.0)
        );
        assert_eq!(rear_skel.palette()[0], Mat4::IDENTITY);
    }
}
