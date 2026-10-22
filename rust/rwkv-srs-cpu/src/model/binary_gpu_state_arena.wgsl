struct ArenaTransfer {
    arena_entity: u32,
    plan_entity: u32,
    _pad0: u32,
    _pad1: u32,
};

struct ArenaTransferParams {
    state_stride: u32,
    transfer_count: u32,
    module_index: u32,
    half_storage: u32,
};

@group(0) @binding(0)
var<storage, read> source_state: array<u32>;
@group(0) @binding(1)
var<storage, read_write> target_state: array<u32>;
@group(0) @binding(2)
var<storage, read> transfers: array<ArenaTransfer>;
@group(0) @binding(3)
var<uniform> params: ArenaTransferParams;
@group(0) @binding(4)
var<storage, read_write> validation_flags: array<atomic<u32>>;

@compute @workgroup_size(256)
fn gather_arena_state(
    @builtin(workgroup_id) workgroup: vec3<u32>,
    @builtin(local_invocation_id) local: vec3<u32>,
) {
    let transfer_index = workgroup.y;
    if (transfer_index >= params.transfer_count) { return; }
    let transfer = transfers[transfer_index];
    let index = workgroup.x * 256u + local.x;
    if (index >= params.state_stride) { return; }
    let source_index = transfer.arena_entity * params.state_stride + index;
    var value: f32;
    if (params.half_storage != 0u) {
        value = unpack2x16float(source_state[source_index / 2u])[source_index % 2u];
    } else {
        value = bitcast<f32>(source_state[source_index]);
    }
    target_state[transfer.plan_entity * params.state_stride + index] = bitcast<u32>(value);
}

@compute @workgroup_size(256)
fn scatter_arena_state(
    @builtin(workgroup_id) workgroup: vec3<u32>,
    @builtin(local_invocation_id) local: vec3<u32>,
) {
    let transfer_index = workgroup.y;
    if (transfer_index >= params.transfer_count) { return; }
    let transfer = transfers[transfer_index];
    let index = workgroup.x * 256u + local.x;
    if (params.half_storage != 0u) {
        if (index >= params.state_stride / 2u) { return; }
        let base = transfer.plan_entity * params.state_stride + index * 2u;
        target_state[transfer.arena_entity * (params.state_stride / 2u) + index] =
            pack_fp16_storage(vec2<f32>(bitcast<f32>(source_state[base]), bitcast<f32>(source_state[base + 1u])));
    } else {
        if (index >= params.state_stride) { return; }
        target_state[transfer.arena_entity * params.state_stride + index] =
            source_state[transfer.plan_entity * params.state_stride + index];
    }
}

@compute @workgroup_size(256)
fn validate_recurrent_state(
    @builtin(workgroup_id) workgroup: vec3<u32>,
    @builtin(local_invocation_id) local: vec3<u32>,
) {
    if (workgroup.y >= params.transfer_count) { return; }
    let local_index = workgroup.x * 256u + local.x;
    if (local_index >= params.state_stride) { return; }
    let index = workgroup.y * params.state_stride + local_index;
    let value = bitcast<f32>(source_state[index]);
    if (value != value || abs(value) > 3.4e38 || (params.half_storage != 0u && !(abs(value) < 65520.0))) {
        atomicStore(&validation_flags[params.module_index], 1u);
    }
}
