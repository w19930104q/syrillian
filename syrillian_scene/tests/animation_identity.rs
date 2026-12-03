use syrillian_asset::{AnimationClip, StreamingAsset};
use syrillian_scene::GltfLoader;

fn sorted_source_node_indices(clip: &AnimationClip) -> Vec<u32> {
    let mut indices = clip
        .channels
        .iter()
        .filter_map(|channel| channel.source_node_index)
        .collect::<Vec<_>>();
    indices.sort_unstable();
    indices
}

fn glb_with_duplicate_wheel_nodes() -> Vec<u8> {
    let animation_data = [
        0.0f32,
        1.0, // input times
        0.0f32,
        0.0,
        0.0,
        1.0,
        0.0f32,
        0.0,
        0.0,
        1.0,
        0.0f32,
        0.0,
        0.0,
        1.0,
        0.0f32,
        0.0,
        0.0,
        1.0,
    ];
    let mut bin = Vec::new();
    for value in animation_data {
        bin.extend_from_slice(&value.to_le_bytes());
    }
    while bin.len() % 4 != 0 {
        bin.push(0);
    }

    let gltf = serde_json::json!({
        "asset": { "version": "2.0" },
        "scene": 0,
        "scenes": [{ "nodes": [0, 1] }],
        "nodes": [
            { "name": "轮子" },
            { "name": "轮子" }
        ],
        "animations": [
            {
                "name": "front_wheel",
                "channels": [
                    {
                        "sampler": 0,
                        "target": { "node": 0, "path": "rotation" }
                    },
                    {
                        "sampler": 1,
                        "target": { "node": 1, "path": "rotation" }
                    }
                ],
                "samplers": [
                    {
                        "input": 0,
                        "output": 1,
                        "interpolation": "LINEAR"
                    },
                    {
                        "input": 0,
                        "output": 2,
                        "interpolation": "LINEAR"
                    }
                ]
            }
        ],
        "buffers": [{ "byteLength": bin.len() }],
        "bufferViews": [
            { "buffer": 0, "byteOffset": 0, "byteLength": 8 },
            { "buffer": 0, "byteOffset": 8, "byteLength": 32 },
            { "buffer": 0, "byteOffset": 40, "byteLength": 32 }
        ],
        "accessors": [
            {
                "bufferView": 0,
                "componentType": 5126,
                "count": 2,
                "type": "SCALAR",
                "min": [0.0],
                "max": [1.0]
            },
            {
                "bufferView": 1,
                "componentType": 5126,
                "count": 2,
                "type": "VEC4"
            },
            {
                "bufferView": 2,
                "componentType": 5126,
                "count": 2,
                "type": "VEC4"
            }
        ]
    });

    let mut json_bytes = serde_json::to_vec(&gltf).expect("animation glTF JSON should serialize");
    while json_bytes.len() % 4 != 0 {
        json_bytes.push(b' ');
    }
    while bin.len() % 4 != 0 {
        bin.push(0);
    }

    let total_length = 12 + 8 + json_bytes.len() + 8 + bin.len();
    let mut glb = Vec::with_capacity(total_length);
    glb.extend_from_slice(b"glTF");
    glb.extend_from_slice(&2u32.to_le_bytes());
    glb.extend_from_slice(&(total_length as u32).to_le_bytes());
    glb.extend_from_slice(&(json_bytes.len() as u32).to_le_bytes());
    glb.extend_from_slice(b"JSON");
    glb.extend_from_slice(&json_bytes);
    glb.extend_from_slice(&(bin.len() as u32).to_le_bytes());
    glb.extend_from_slice(b"BIN\0");
    glb.extend_from_slice(&bin);
    glb
}

#[test]
fn imported_duplicate_nodes_keep_distinct_animation_identities() {
    let packaged = GltfLoader::extract_packaged_scene_from_buffer(
        &glb_with_duplicate_wheel_nodes(),
        "duplicate_wheels",
    )
    .expect("duplicate-wheel glTF should import");

    assert_eq!(packaged.animations.len(), 1);
    let clip: &AnimationClip = &packaged.animations[0].asset;
    let encoded_clip: serde_json::Value =
        serde_json::from_str(&clip.encode().payload).expect("encoded clip should be JSON");
    assert_eq!(clip.channels.len(), 2);
    assert!(clip
        .channels
        .iter()
        .all(|channel| channel.target_name == "轮子"));
    assert_eq!(sorted_source_node_indices(clip), vec![0, 1]);
    assert_eq!(
        encoded_clip["channels"]
            .as_array()
            .expect("encoded clip channels")
            .iter()
            .filter_map(|channel| channel["source_node_index"].as_u64())
            .count(),
        2
    );

    let prefab = &packaged.prefab.asset;
    let encoded_prefab: serde_json::Value =
        serde_json::from_str(&prefab.encode().payload).expect("encoded prefab should be JSON");
    assert_eq!(prefab.nodes.len(), 2);
    assert!(prefab.nodes.iter().all(|node| node.name == "轮子"));
    let mut prefab_indices = prefab
        .nodes
        .iter()
        .filter_map(|node| node.source_node_index)
        .collect::<Vec<_>>();
    prefab_indices.sort_unstable();
    assert_eq!(prefab_indices, vec![0, 1]);
    assert_eq!(
        encoded_prefab["nodes"]
            .as_array()
            .expect("encoded prefab nodes")
            .iter()
            .filter_map(|node| node["source_node_index"].as_u64())
            .count(),
        2
    );
}
