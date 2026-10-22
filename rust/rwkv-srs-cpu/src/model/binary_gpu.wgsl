/*__PREDICTION_F16_ENABLE__*/
/*__STATE_STORAGE_ROUNDING__*/

const ROUND_CARD_NOTE_STATE: bool = false;

fn stored_process_state(value: f32) -> f32 {
    if (ROUND_CARD_NOTE_STATE && params._pad1 != 0u) {
        return unpack2x16float(fp16_storage_bits(value)).x;
    }
    return value;
}

// Shared-row helpers are also instantiated by V1's arithmetic experiment.
// Binary-model prediction retains its existing FP32 calculation policy.
const FULL_F16_MATH: bool = false;
const HALF_READOUT_FOUR: bool = false;

const CHANNELS: u32 = 128u;
const HEADS: u32 = 4u;
const HEAD_SIZE: u32 = 32u;
const STATE_LAYER_STRIDE: u32 = 4352u;
const TIME_STATE_OFFSET: u32 = 128u;
const CHANNEL_STATE_OFFSET: u32 = 4224u;
const INVALID_INDEX: u32 = 0xffffffffu;
const REDUCTION_LANES: u32 = 64u;
const SMALL_STRIDE: u32 = 128u;
const LARGE_STRIDE: u32 = 512u;
const EXTRA_STRIDE: u32 = 448u;

const BUF_X: u32 = 0u;
const BUF_NORM: u32 = 1u;
const BUF_TMP0: u32 = 2u;
const BUF_TMP1: u32 = 3u;
const BUF_R: u32 = 4u;
const BUF_K: u32 = 5u;
const BUF_V: u32 = 6u;
const BUF_D: u32 = 7u;
const BUF_A: u32 = 8u;
const BUF_G: u32 = 9u;
const BUF_K_DEFORMED: u32 = 10u;
const BUF_OUT: u32 = 11u;
const BUF_X_RESIDUAL: u32 = 12u;
const BUF_TMP0_SILU: u32 = 13u;
const BUF_X_SILU: u32 = 14u;
const BUF_K_SCALE_SIGMOID: u32 = 15u;
const BUF_V_SCALE_SIGMOID: u32 = 16u;
const BUF_TMP1_SIGMOID: u32 = 17u;
const BUF_A_SIGMOID: u32 = 18u;
const BUF_TMP0_SIGMOID: u32 = 19u;
const BUF_TMP0_TANH: u32 = 20u;
const BUF_D_DECAY: u32 = 21u;
const BUF_TMP1_RELU_SQUARED: u32 = 22u;
const BUF_TMP0_RELU: u32 = 23u;
const R_OFFSET: u32 = 128u;
const K_OFFSET: u32 = 256u;
const V_OFFSET: u32 = 384u;
const D_OFFSET: u32 = 192u;
const A_OFFSET: u32 = 320u;
const G_OFFSET: u32 = 0u;
const OUT_OFFSET: u32 = 128u;
const V0_OFFSET: u32 = 256u;
const AUX_OFFSET: u32 = 384u;

struct LayerMeta {
    ln_w: u32,
    ln_b: u32,
    lerp: u32,
    bonus: u32,
    wr: u32,
    wk: u32,
    wv: u32,
    wo: u32,
    ks_w: u32,
    ks_b: u32,
    vs_w: u32,
    vs_b: u32,
    vl_a: u32,
    vl_b: u32,
    vl_bias: u32,
    al_a: u32,
    al_b: u32,
    al_bias: u32,
    dl_a: u32,
    dl_b: u32,
    dl_bias: u32,
    gl_a: u32,
    gl_b: u32,
    gn_w: u32,
    gn_b: u32,
    cln_w: u32,
    cln_b: u32,
    clerp: u32,
    cwk: u32,
    cwv: u32,
    channel_dim: u32,
    module_index: u32,
    entity_stride: u32,
    local_layer: u32,
};

struct ModelMetadata {
    layers: array<LayerMeta, 16>,
    normalization_weights: array<f32>,
};

struct DispatchParams {
    row_count: u32,
    module_index: u32,
    layer_index: u32,
    local_layer: u32,
    layers: u32,
    segment_count: u32,
    dispatch_width: u32,
    _pad1: u32,
};

struct SegmentMeta {
    start: u32,
    count: u32,
    state_slot: u32,
    has_state: u32,
};

@group(0) @binding(0)
var<storage, read> model_weights: array<f32>;
@group(0) @binding(1)
var<storage, read> model_metadata: ModelMetadata;
@group(0) @binding(2)
var<storage, read> feature_rows: array<f32>;
@group(0) @binding(3)
var<storage, read_write> hidden_rows: array<f32>;
@group(0) @binding(4)
var<storage, read_write> v0_rows: array<f32>;
@group(0) @binding(5)
var<storage, read> segment_metadata: array<SegmentMeta>;
@group(0) @binding(6)
var<storage, read> segment_rows: array<u32>;
@group(0) @binding(7)
var<storage, read> commit_rows: array<u32>;
@group(0) @binding(8)
var<storage, read_write> recurrent_states: array<f32>;
@group(0) @binding(9)
var<storage, read_write> probabilities: array<f32>;
@group(0) @binding(10)
var<storage, read> output_slots: array<u32>;
// Prediction-only fused bindings. They are referenced only by
// `predict_observational`, so the existing process pipelines retain their
// established automatic bind-group layouts and resource counts.
@group(0) @binding(11)
var<storage, read> prediction_card_states: array</*__PREDICTION_STATE_TYPE__*/>;
@group(0) @binding(12)
var<storage, read> prediction_deck_states: array</*__PREDICTION_STATE_TYPE__*/>;
@group(0) @binding(13)
var<storage, read> prediction_note_states: array</*__PREDICTION_STATE_TYPE__*/>;
@group(0) @binding(14)
var<storage, read> prediction_preset_states: array</*__PREDICTION_STATE_TYPE__*/>;
@group(0) @binding(15)
var<storage, read> prediction_user_states: array</*__PREDICTION_STATE_TYPE__*/>;
@group(0) @binding(16)
var<storage, read> prediction_state_slots: array<u32>;
/*__COMPACT_WEIGHT_BINDING__*/

@group(1) @binding(0)
var<uniform> params: DispatchParams;

var<workgroup> x: array<f32, /*__PREDICTION_SMALL_VALUES__*/>;
var<workgroup> norm_values: array<f32, /*__PREDICTION_SMALL_VALUES__*/>;
var<workgroup> tmp0: array<f32, /*__PREDICTION_LARGE_VALUES__*/>;
var<workgroup> tmp1: array<f32, /*__PREDICTION_LARGE_VALUES__*/>;
var<workgroup> extra: array<f32, /*__PREDICTION_EXTRA_VALUES__*/>;

fn normalization_weight(offset: u32) -> f32 {
    return model_metadata.normalization_weights[offset];
}

fn scratch_value(buffer: u32, index: u32) -> f32 {
    switch buffer {
        case BUF_X: { return x[index]; }
        case BUF_NORM: { return norm_values[index]; }
        case BUF_TMP0: { return tmp0[index]; }
        case BUF_TMP1: { return tmp1[index]; }
        case BUF_R: { return tmp0[R_OFFSET + index]; }
        case BUF_K: { return tmp0[K_OFFSET + index]; }
        case BUF_V: { return tmp0[V_OFFSET + index]; }
        case BUF_D: { return tmp1[D_OFFSET + index]; }
        case BUF_A: { return tmp1[A_OFFSET + index]; }
        case BUF_G: { return extra[G_OFFSET + index]; }
        case BUF_K_DEFORMED: { return norm_values[index]; }
        default: { return extra[OUT_OFFSET + index]; }
    }
}

fn set_scratch_value(buffer: u32, index: u32, value: f32) {
    switch buffer {
        case BUF_X: { x[index] = value; }
        case BUF_NORM: { norm_values[index] = value; }
        case BUF_TMP0: { tmp0[index] = value; }
        case BUF_TMP1: { tmp1[index] = value; }
        case BUF_R: { tmp0[R_OFFSET + index] = value; }
        case BUF_K: { tmp0[K_OFFSET + index] = value; }
        case BUF_V: { tmp0[V_OFFSET + index] = value; }
        case BUF_D: { tmp1[D_OFFSET + index] = value; }
        case BUF_A: { tmp1[A_OFFSET + index] = value; }
        case BUF_G: { extra[G_OFFSET + index] = value; }
        case BUF_K_DEFORMED: { norm_values[index] = value; }
        default: { extra[OUT_OFFSET + index] = value; }
    }
}

// Projection-output transforms are used only by the fused observational
// predictor. Keep them out of the generic scratch setter so adding a new
// prediction optimization cannot perturb the independently qualified
// layer-by-layer processing/fallback pipelines.
fn set_prediction_scratch_value(buffer: u32, index: u32, value: f32) {
    switch buffer {
        case BUF_X_RESIDUAL: { x[index] += value; }
        case BUF_TMP0_SILU: { tmp0[index] = value * sigmoid(value); }
        case BUF_X_SILU: { x[index] = value * sigmoid(value); }
        case BUF_K_SCALE_SIGMOID: { extra[AUX_OFFSET + index] = sigmoid(value); }
        case BUF_V_SCALE_SIGMOID: {
            extra[AUX_OFFSET + HEADS + index] = sigmoid(value);
        }
        case BUF_TMP1_SIGMOID: { tmp1[index] = sigmoid(value); }
        case BUF_A_SIGMOID: { tmp1[A_OFFSET + index] = sigmoid(value); }
        case BUF_TMP0_SIGMOID: { tmp0[index] = sigmoid(value); }
        case BUF_TMP0_TANH: { tmp0[index] = tanh(value); }
        case BUF_D_DECAY: {
            let decay_value = -value;
            let softplus = max(decay_value, 0.0) + log(1.0 + exp(-abs(decay_value)));
            tmp1[D_OFFSET + index] = exp(-exp(-0.5 - softplus));
        }
        case BUF_TMP1_RELU_SQUARED: {
            let activated = max(value, 0.0);
            tmp1[index] = activated * activated;
        }
        case BUF_TMP0_RELU: { tmp0[index] = max(value, 0.0); }
        default: { set_scratch_value(buffer, index, value); }
    }
}

/*__LINEAR_FUNCTIONS__*/

fn sigmoid(value: f32) -> f32 {
    return 1.0 / (1.0 + exp(-value));
}

fn bounded_product2(left: f32, right: f32) -> f32 {
    return left * right;
}

fn bounded_product3(first: f32, second: f32, third: f32) -> f32 {
    return first * second * third;
}

fn copy_values(input: u32, output: u32, count: u32, lane: u32) {
    var index = lane;
    loop {
        if (index >= count) { break; }
        set_scratch_value(output, index, scratch_value(input, index));
        index += 128u;
    }
    workgroupBarrier();
}

fn silu_in_place(values: u32, count: u32, lane: u32) {
    var index = lane;
    loop {
        if (index >= count) { break; }
        let value = scratch_value(values, index);
        set_scratch_value(values, index, value * sigmoid(value));
        index += 128u;
    }
    workgroupBarrier();
}

fn sigmoid_in_place(values: u32, count: u32, lane: u32) {
    var index = lane;
    loop {
        if (index >= count) { break; }
        set_scratch_value(values, index, sigmoid(scratch_value(values, index)));
        index += 128u;
    }
    workgroupBarrier();
}

fn tanh_in_place(values: u32, count: u32, lane: u32) {
    var index = lane;
    loop {
        if (index >= count) { break; }
        set_scratch_value(values, index, tanh(scratch_value(values, index)));
        index += 128u;
    }
    workgroupBarrier();
}

fn relu_in_place(values: u32, count: u32, square: bool, lane: u32) {
    var index = lane;
    loop {
        if (index >= count) { break; }
        let value = max(scratch_value(values, index), 0.0);
        set_scratch_value(values, index, select(value, value * value, square));
        index += 128u;
    }
    workgroupBarrier();
}

fn layer_norm(
    input: u32,
    output: u32,
    count: u32,
    weight_offset: u32,
    bias_offset: u32,
    lane: u32,
) {
    var sum = 0.0;
    var index = lane;
    if (lane < REDUCTION_LANES) {
        loop {
            if (index >= count) { break; }
            sum += scratch_value(input, index);
            index += REDUCTION_LANES;
        }
        extra[AUX_OFFSET + lane] = sum;
    }
    workgroupBarrier();
    var stride = REDUCTION_LANES / 2u;
    loop {
        if (stride == 0u) { break; }
        if (lane < stride) {
            extra[AUX_OFFSET + lane] += extra[AUX_OFFSET + lane + stride];
        }
        workgroupBarrier();
        stride >>= 1u;
    }
    let mean = extra[AUX_OFFSET] / f32(count);
    // Every invocation must capture the mean before reduction lanes reuse
    // its shared slot for variance. Separate waves are not lockstep.
    workgroupBarrier();

    var variance_sum = 0.0;
    index = lane;
    if (lane < REDUCTION_LANES) {
        loop {
            if (index >= count) { break; }
            let centered = scratch_value(input, index) - mean;
            variance_sum += centered * centered;
            index += REDUCTION_LANES;
        }
        extra[AUX_OFFSET + lane] = variance_sum;
    }
    workgroupBarrier();
    stride = REDUCTION_LANES / 2u;
    loop {
        if (stride == 0u) { break; }
        if (lane < stride) {
            extra[AUX_OFFSET + lane] += extra[AUX_OFFSET + lane + stride];
        }
        workgroupBarrier();
        stride >>= 1u;
    }
    let inverse_std = inverseSqrt(extra[AUX_OFFSET] / f32(count) + 0.00001);
    index = lane;
    loop {
        if (index >= count) { break; }
        set_scratch_value(
            output,
            index,
            (scratch_value(input, index) - mean) * inverse_std
                * normalization_weight(weight_offset + index)
                + f32(model_weights[bias_offset + index]),
        );
        index += 128u;
    }
    workgroupBarrier();
}

fn lerp_part_state(
    output: u32,
    part: u32,
    layer_info: LayerMeta,
    shifted: f32,
    lane: u32,
) {
    let current = norm_values[lane];
    set_scratch_value(
        output,
        lane,
        current + (shifted - current)
            * f32(model_weights[layer_info.lerp + part * CHANNELS + lane]),
    );
    workgroupBarrier();
}

fn lerp_prediction_time_state(layer_info: LayerMeta, shifted: f32, lane: u32) {
    let current = norm_values[lane];
    let delta = shifted - current;
    tmp0[lane] = current + delta * f32(model_weights[layer_info.lerp + lane]);
    tmp1[lane] = current + delta
        * f32(model_weights[layer_info.lerp + CHANNELS + lane]);
    tmp0[V_OFFSET + lane] = current + delta
        * f32(model_weights[layer_info.lerp + 2u * CHANNELS + lane]);
    tmp1[D_OFFSET + lane] = current + delta
        * f32(model_weights[layer_info.lerp + 3u * CHANNELS + lane]);
    tmp1[A_OFFSET + lane] = current + delta
        * f32(model_weights[layer_info.lerp + 4u * CHANNELS + lane]);
    extra[G_OFFSET + lane] = current + delta
        * f32(model_weights[layer_info.lerp + 5u * CHANNELS + lane]);
    norm_values[lane] = current + delta
        * f32(model_weights[layer_info.lerp + 6u * CHANNELS + lane]);
    extra[OUT_OFFSET + lane] = current + delta
        * f32(model_weights[layer_info.lerp + 7u * CHANNELS + lane]);
    workgroupBarrier();
}

fn normalize_kv(lane: u32) {
    if (lane < HEADS) {
        let base = lane * HEAD_SIZE;
        var k_sum = 0.0;
        var v_sum = 0.0;
        var index = 0u;
        loop {
            if (index >= HEAD_SIZE) { break; }
            let k = tmp0[K_OFFSET + base + index];
            let v = tmp0[V_OFFSET + base + index];
            k_sum += k * k;
            v_sum += v * v;
            index += 1u;
        }
        let k_norm = max(sqrt(k_sum), 0.000000059604645);
        let v_norm = max(sqrt(v_sum), 0.000000059604645);
        let k_scale = extra[AUX_OFFSET + lane];
        let v_scale = extra[AUX_OFFSET + 4u + lane];
        index = 0u;
        loop {
            if (index >= HEAD_SIZE) { break; }
            let channel = base + index;
            let deformed = tmp0[K_OFFSET + channel] / k_norm * k_scale;
            norm_values[channel] = deformed;
            tmp0[K_OFFSET + channel] = deformed * tmp1[A_OFFSET + channel];
            tmp0[V_OFFSET + channel] = tmp0[V_OFFSET + channel] / v_norm * v_scale;
            index += 1u;
        }
    }
    workgroupBarrier();
}

fn recurrent_output(
    commit: bool,
    lane: u32,
    state: ptr<function, array<f32, 32>>,
) {
    let head = lane / HEAD_SIZE;
    let vector_base = head * HEAD_SIZE;
    var deformation = 0.0;
    var column = 0u;
    loop {
        if (column >= HEAD_SIZE) { break; }
        deformation += (*state)[column] * norm_values[vector_base + column];
        column += 1u;
    }
    let value = tmp0[V_OFFSET + lane];
    var output = 0.0;
    column = 0u;
    loop {
        if (column >= HEAD_SIZE) { break; }
        let vector_channel = vector_base + column;
        let next = (*state)[column] * tmp1[D_OFFSET + vector_channel]
            - deformation * tmp0[K_OFFSET + vector_channel]
            + value * tmp0[K_OFFSET + vector_channel];
        if (commit) {
            (*state)[column] = stored_process_state(next);
        }
        output += next * tmp0[R_OFFSET + vector_channel];
        column += 1u;
    }
    extra[OUT_OFFSET + lane] = output;
    workgroupBarrier();
}

fn group_norm_and_bonus(layer_info: LayerMeta, lane: u32) {
    if (lane < HEADS) {
        let base = lane * HEAD_SIZE;
        var sum = 0.0;
        var index = 0u;
        loop {
            if (index >= HEAD_SIZE) { break; }
            sum += extra[OUT_OFFSET + base + index];
            index += 1u;
        }
        let mean = sum / 32.0;
        var variance = 0.0;
        index = 0u;
        loop {
            if (index >= HEAD_SIZE) { break; }
            let centered = extra[OUT_OFFSET + base + index] - mean;
            variance += centered * centered;
            index += 1u;
        }
        let inverse_std = inverseSqrt(variance / 32.0 + 0.00064);
        var bonus = 0.0;
        index = 0u;
        loop {
            if (index >= HEAD_SIZE) { break; }
            let channel = base + index;
            extra[OUT_OFFSET + channel] = (extra[OUT_OFFSET + channel] - mean)
                * inverse_std * normalization_weight(layer_info.gn_w + channel)
                + f32(model_weights[layer_info.gn_b + channel]);
            bonus += tmp0[R_OFFSET + channel]
                * f32(model_weights[layer_info.bonus + channel])
                * tmp0[K_OFFSET + channel];
            index += 1u;
        }
        extra[AUX_OFFSET + lane] = bonus;
    }
    workgroupBarrier();
    extra[OUT_OFFSET + lane] = extra[G_OFFSET + lane]
        * (extra[OUT_OFFSET + lane]
            + extra[AUX_OFFSET + lane / HEAD_SIZE] * tmp0[V_OFFSET + lane]);
    workgroupBarrier();
}

@compute @workgroup_size(128)
fn project_features(
    @builtin(workgroup_id) workgroup: vec3<u32>,
    @builtin(local_invocation_id) local: vec3<u32>,
) {
    let row = workgroup.x + workgroup.y * params.dispatch_width;
    let lane = local.x;
    if (row >= params.row_count) { return; }
    if (lane < /*__FEATURE_DIM__*/u) {
        x[lane] = feature_rows[row * /*__FEATURE_DIM__*/u + lane];
    }
    workgroupBarrier();
    linear_x(BUF_TMP0, /*__FEATURE_DIM__*/u, 512u, /*__FEATURES_INPUT_W__*/u, /*__FEATURES_INPUT_B__*/u, lane);
    silu_in_place(BUF_TMP0, 512u, lane);
    layer_norm(BUF_TMP0, BUF_TMP1, 512u, /*__FEATURES_NORM_W__*/u, /*__FEATURES_NORM_B__*/u, lane);
    linear_tmp1(BUF_X, 512u, CHANNELS, /*__FEATURES_OUTPUT_W__*/u, /*__FEATURES_OUTPUT_B__*/u, lane);
    silu_in_place(BUF_X, CHANNELS, lane);
    hidden_rows[row * CHANNELS + lane] = x[lane];
}

@compute @workgroup_size(128)
fn run_module_layer(
    @builtin(workgroup_id) workgroup: vec3<u32>,
    @builtin(local_invocation_id) local: vec3<u32>,
) {
    let segment_index = workgroup.x + workgroup.y * params.dispatch_width;
    let lane = local.x;
    if (segment_index >= params.segment_count) { return; }
    let segment = segment_metadata[segment_index];
    let layer_info = model_metadata.layers[params.layer_index];
    let state_base = segment.state_slot * params.layers * STATE_LAYER_STRIDE
        + params.local_layer * STATE_LAYER_STRIDE;
    var has_state = segment.has_state != 0u;
    var committed = false;
    var time_shift = recurrent_states[state_base + lane];
    var channel_shift = recurrent_states[state_base + CHANNEL_STATE_OFFSET + lane];
    var time_state: array<f32, 32>;
    var column = 0u;
    loop {
        if (column >= HEAD_SIZE) { break; }
        time_state[column] = recurrent_states[
            state_base + TIME_STATE_OFFSET + lane * HEAD_SIZE + column
        ];
        column += 1u;
    }

    var position = 0u;
    loop {
        if (position >= segment.count) { break; }
        let row = segment_rows[segment.start + position];
        let commit = commit_rows[row] != 0u;
        x[lane] = hidden_rows[row * CHANNELS + lane];
        workgroupBarrier();
        layer_norm(BUF_X, BUF_NORM, CHANNELS, layer_info.ln_w, layer_info.ln_b, lane);
        let next_time_shift = norm_values[lane];
        let shifted_time = select(norm_values[lane], time_shift, has_state);

        lerp_part_state(BUF_TMP0, 0u, layer_info, shifted_time, lane);
        linear_tmp0(BUF_R, CHANNELS, CHANNELS, layer_info.wr, INVALID_INDEX, lane);
        lerp_part_state(BUF_TMP0, 1u, layer_info, shifted_time, lane);
        linear_tmp0(BUF_K, CHANNELS, CHANNELS, layer_info.wk, INVALID_INDEX, lane);
        lerp_part_state(BUF_V, 2u, layer_info, shifted_time, lane);
        lerp_part_state(BUF_D, 3u, layer_info, shifted_time, lane);
        lerp_part_state(BUF_A, 4u, layer_info, shifted_time, lane);
        lerp_part_state(BUF_G, 5u, layer_info, shifted_time, lane);
        lerp_part_state(BUF_TMP0, 6u, layer_info, shifted_time, lane);
        linear_tmp0(BUF_TMP1, CHANNELS, HEADS, layer_info.ks_w, layer_info.ks_b, lane);
        sigmoid_in_place(BUF_TMP1, HEADS, lane);
        if (lane < HEADS) { extra[AUX_OFFSET + lane] = tmp1[lane]; }
        workgroupBarrier();
        lerp_part_state(BUF_TMP0, 7u, layer_info, shifted_time, lane);
        linear_tmp0(BUF_TMP1, CHANNELS, HEADS, layer_info.vs_w, layer_info.vs_b, lane);
        sigmoid_in_place(BUF_TMP1, HEADS, lane);
        if (lane < HEADS) { extra[AUX_OFFSET + 4u + lane] = tmp1[lane]; }
        workgroupBarrier();

        if (params.local_layer == 0u) {
            linear_v(BUF_TMP0, CHANNELS, CHANNELS, layer_info.wv, INVALID_INDEX, lane);
            copy_values(BUF_TMP0, BUF_V, CHANNELS, lane);
            v0_rows[row * CHANNELS + lane] = tmp0[V_OFFSET + lane];
            workgroupBarrier();
        } else {
            linear_v(BUF_TMP0, CHANNELS, 8u, layer_info.vl_a, INVALID_INDEX, lane);
            linear_tmp0(BUF_TMP1, 8u, CHANNELS, layer_info.vl_b, layer_info.vl_bias, lane);
            sigmoid_in_place(BUF_TMP1, CHANNELS, lane);
            linear_v(BUF_OUT, CHANNELS, CHANNELS, layer_info.wv, INVALID_INDEX, lane);
            tmp0[V_OFFSET + lane] = extra[OUT_OFFSET + lane]
                + (v0_rows[row * CHANNELS + lane] - extra[OUT_OFFSET + lane]) * tmp1[lane];
            workgroupBarrier();
        }

        linear_a(BUF_TMP0, CHANNELS, 16u, layer_info.al_a, INVALID_INDEX, lane);
        linear_tmp0(BUF_TMP1, 16u, CHANNELS, layer_info.al_b, layer_info.al_bias, lane);
        sigmoid_in_place(BUF_TMP1, CHANNELS, lane);
        copy_values(BUF_TMP1, BUF_A, CHANNELS, lane);
        linear_g(BUF_TMP0, CHANNELS, 16u, layer_info.gl_a, INVALID_INDEX, lane);
        sigmoid_in_place(BUF_TMP0, 16u, lane);
        linear_tmp0(BUF_G, 16u, CHANNELS, layer_info.gl_b, INVALID_INDEX, lane);
        linear_d(BUF_TMP0, CHANNELS, 16u, layer_info.dl_a, INVALID_INDEX, lane);
        tanh_in_place(BUF_TMP0, 16u, lane);
        linear_tmp0(BUF_D, 16u, CHANNELS, layer_info.dl_b, layer_info.dl_bias, lane);
        let decay_value = -tmp1[D_OFFSET + lane];
        let softplus = max(decay_value, 0.0) + log(1.0 + exp(-abs(decay_value)));
        tmp1[D_OFFSET + lane] = exp(-exp(-0.5 - softplus));
        workgroupBarrier();

        normalize_kv(lane);
        recurrent_output(commit, lane, &time_state);
        group_norm_and_bonus(layer_info, lane);
        linear_out(BUF_TMP0, CHANNELS, CHANNELS, layer_info.wo, INVALID_INDEX, lane);
        x[lane] += tmp0[lane];
        workgroupBarrier();

        layer_norm(BUF_X, BUF_NORM, CHANNELS, layer_info.cln_w, layer_info.cln_b, lane);
        let next_channel_shift = norm_values[lane];
        let shifted_channel = select(norm_values[lane], channel_shift, has_state);
        tmp0[lane] = norm_values[lane] + (shifted_channel - norm_values[lane])
            * f32(model_weights[layer_info.clerp + lane]);
        workgroupBarrier();
        linear_tmp0(BUF_TMP1, CHANNELS, layer_info.channel_dim, layer_info.cwk, INVALID_INDEX, lane);
        relu_in_place(BUF_TMP1, layer_info.channel_dim, true, lane);
        linear_tmp1(BUF_OUT, layer_info.channel_dim, CHANNELS, layer_info.cwv, INVALID_INDEX, lane);
        let result = x[lane] + extra[OUT_OFFSET + lane];
        hidden_rows[row * CHANNELS + lane] = result;
        if (commit) {
            time_shift = stored_process_state(next_time_shift);
            channel_shift = stored_process_state(next_channel_shift);
            has_state = true;
            committed = true;
        }
        workgroupBarrier();
        position += 1u;
    }

    if (committed) {
        recurrent_states[state_base + lane] = time_shift;
        recurrent_states[state_base + CHANNEL_STATE_OFFSET + lane] = channel_shift;
        column = 0u;
        loop {
            if (column >= HEAD_SIZE) { break; }
            recurrent_states[state_base + TIME_STATE_OFFSET + lane * HEAD_SIZE + column] =
                time_state[column];
            column += 1u;
        }
    }
}

@compute @workgroup_size(128)
fn probability_head(
    @builtin(workgroup_id) workgroup: vec3<u32>,
    @builtin(local_invocation_id) local: vec3<u32>,
) {
    let row = workgroup.x + workgroup.y * params.dispatch_width;
    let lane = local.x;
    if (row >= params.row_count) { return; }
    let output_slot = output_slots[row];
    if (output_slot == INVALID_INDEX) { return; }
    x[lane] = hidden_rows[row * CHANNELS + lane];
    workgroupBarrier();
    layer_norm(BUF_X, BUF_NORM, CHANNELS, /*__PREHEAD_W__*/u, /*__PREHEAD_B__*/u, lane);
    linear_norm(BUF_TMP0, CHANNELS, 512u, /*__HEAD_P_W__*/u, /*__HEAD_P_B__*/u, lane);
    relu_in_place(BUF_TMP0, 512u, false, lane);
    linear_tmp0(BUF_TMP1, 512u, 1u, /*__PASS_LINEAR_W__*/u, /*__PASS_LINEAR_B__*/u, lane);
    if (lane == 0u) {
        probabilities[output_slot] = sigmoid(tmp1[0]);
    }
}

// A prediction query is observational, including when several rows reference
// the same identity. It therefore has no recurrence dependency on another
// query in the batch. Keep each complete row in one workgroup and carry the
// hidden vector through all 16 layers locally, matching V1's large-boundary
// fused prediction organization instead of serializing a user segment.
fn prediction_state_value(module_index: u32, index: u32) -> f32 {
    switch module_index {
        case 0u: { return f32(prediction_card_states[index]); }
        case 1u: { return f32(prediction_deck_states[index]); }
        case 2u: { return f32(prediction_note_states[index]); }
        case 3u: { return f32(prediction_preset_states[index]); }
        default: { return f32(prediction_user_states[index]); }
    }
}

// Prediction never commits recurrent state. Factor the hypothetical RWKV
// update into the same observational matrix/vector product used by V1 instead
// of materializing one private 32-value next-state row per invocation. The
// direct form is:
//
//   next[i,j] = state[i,j] * d[j]
//             - dot(state[i,:], k_deformed[:]) * k[j]
//             + v[i] * k[j]
//   output[i] = dot(next[i,:], r[:])
//
// Regrouping the two rank-one terms produces the implementation below while
// preserving the model's FP32 state and leaving the resident mirror read-only.
// Avoiding the private array is critical on GPU drivers that otherwise spill
// 128 * 32 values per workgroup into scratch memory.
fn observational_recurrent_output(
    module_index: u32,
    state_base: u32,
    has_state: bool,
    lane: u32,
) {
    if (lane < HEADS) {
        let vector_base = lane * HEAD_SIZE;
        var key_readout = 0.0;
        var index = 0u;
        loop {
            if (index >= HEAD_SIZE) { break; }
            let channel = vector_base + index;
            key_readout += tmp0[K_OFFSET + channel] * tmp0[R_OFFSET + channel];
            index += 1u;
        }
        extra[AUX_OFFSET + lane] = key_readout;
    }
    workgroupBarrier();

    let head = lane / HEAD_SIZE;
    let row = lane % HEAD_SIZE;
    let vector_base = head * HEAD_SIZE;
    let key_readout = extra[AUX_OFFSET + head];
    var output = 0.0;
    var column = 0u;
    loop {
        if (column >= HEAD_SIZE) { break; }
        let vector_channel = vector_base + column;
        let query = tmp1[D_OFFSET + vector_channel] * tmp0[R_OFFSET + vector_channel]
            - key_readout * norm_values[vector_channel];
        if (has_state) {
            let state_offset = state_base
                + TIME_STATE_OFFSET
                + lane * HEAD_SIZE
                + column;
            output += prediction_state_value(module_index, state_offset) * query;
        }
        column += 1u;
    }
    extra[OUT_OFFSET + lane] = output + tmp0[V_OFFSET + lane] * key_readout;
    workgroupBarrier();
}

fn run_observational_layer(
    module_index: u32,
    layer_index: u32,
    local_layer: u32,
    layers: u32,
    encoded_slot: u32,
    lane: u32,
) {
    let layer_info = model_metadata.layers[layer_index];
    let has_state = encoded_slot != INVALID_INDEX;
    let state_slot = select(0u, encoded_slot, has_state);
    let state_base = state_slot * layers * STATE_LAYER_STRIDE
        + local_layer * STATE_LAYER_STRIDE;
    let time_shift = prediction_state_value(module_index, state_base + lane);
    let channel_shift = prediction_state_value(
        module_index,
        state_base + CHANNEL_STATE_OFFSET + lane,
    );

    layer_norm(BUF_X, BUF_NORM, CHANNELS, layer_info.ln_w, layer_info.ln_b, lane);
    let shifted_time = select(norm_values[lane], time_shift, has_state);

    lerp_prediction_time_state(layer_info, shifted_time, lane);
    linear_tmp0(BUF_R, CHANNELS, CHANNELS, layer_info.wr, INVALID_INDEX, lane);
    linear_tmp1(BUF_K, CHANNELS, CHANNELS, layer_info.wk, INVALID_INDEX, lane);
    prediction_linear_norm(BUF_K_SCALE_SIGMOID, CHANNELS, HEADS, layer_info.ks_w, layer_info.ks_b, lane);
    prediction_linear_out(BUF_V_SCALE_SIGMOID, CHANNELS, HEADS, layer_info.vs_w, layer_info.vs_b, lane);

    if (local_layer == 0u) {
        linear_v(BUF_TMP0, CHANNELS, CHANNELS, layer_info.wv, INVALID_INDEX, lane);
        copy_values(BUF_TMP0, BUF_V, CHANNELS, lane);
        extra[V0_OFFSET + lane] = tmp0[V_OFFSET + lane];
        workgroupBarrier();
    } else {
        linear_v(BUF_TMP0, CHANNELS, 8u, layer_info.vl_a, INVALID_INDEX, lane);
        prediction_linear_tmp0(BUF_TMP1_SIGMOID, 8u, CHANNELS, layer_info.vl_b, layer_info.vl_bias, lane);
        linear_v(BUF_OUT, CHANNELS, CHANNELS, layer_info.wv, INVALID_INDEX, lane);
        tmp0[V_OFFSET + lane] = extra[OUT_OFFSET + lane]
            + (extra[V0_OFFSET + lane] - extra[OUT_OFFSET + lane]) * tmp1[lane];
        workgroupBarrier();
    }

    linear_a(BUF_TMP0, CHANNELS, 16u, layer_info.al_a, INVALID_INDEX, lane);
    prediction_linear_tmp0(BUF_A_SIGMOID, 16u, CHANNELS, layer_info.al_b, layer_info.al_bias, lane);
    prediction_linear_g(BUF_TMP0_SIGMOID, CHANNELS, 16u, layer_info.gl_a, INVALID_INDEX, lane);
    linear_tmp0(BUF_G, 16u, CHANNELS, layer_info.gl_b, INVALID_INDEX, lane);
    prediction_linear_d(BUF_TMP0_TANH, CHANNELS, 16u, layer_info.dl_a, INVALID_INDEX, lane);
    prediction_linear_tmp0(BUF_D_DECAY, 16u, CHANNELS, layer_info.dl_b, layer_info.dl_bias, lane);

    normalize_kv(lane);
    observational_recurrent_output(module_index, state_base, has_state, lane);
    group_norm_and_bonus(layer_info, lane);
    prediction_linear_out(BUF_X_RESIDUAL, CHANNELS, CHANNELS, layer_info.wo, INVALID_INDEX, lane);

    layer_norm(BUF_X, BUF_NORM, CHANNELS, layer_info.cln_w, layer_info.cln_b, lane);
    let shifted_channel = select(norm_values[lane], channel_shift, has_state);
    tmp0[lane] = norm_values[lane] + (shifted_channel - norm_values[lane])
        * f32(model_weights[layer_info.clerp + lane]);
    workgroupBarrier();
    prediction_linear_tmp0(BUF_TMP1_RELU_SQUARED, CHANNELS, layer_info.channel_dim, layer_info.cwk, INVALID_INDEX, lane);
    prediction_linear_tmp1(BUF_X_RESIDUAL, layer_info.channel_dim, CHANNELS, layer_info.cwv, INVALID_INDEX, lane);
}

@compute @workgroup_size(128)
fn predict_observational(
    @builtin(workgroup_id) workgroup: vec3<u32>,
    @builtin(local_invocation_id) local: vec3<u32>,
) {
    let row = workgroup.x + workgroup.y * params.dispatch_width;
    let lane = local.x;
    if (row >= params.row_count) { return; }
    if (lane < /*__FEATURE_DIM__*/u) {
        x[lane] = feature_rows[row * /*__FEATURE_DIM__*/u + lane];
    }
    workgroupBarrier();
    prediction_linear_x(BUF_TMP0_SILU, /*__FEATURE_DIM__*/u, 512u, /*__FEATURES_INPUT_W__*/u, /*__FEATURES_INPUT_B__*/u, lane);
    layer_norm(BUF_TMP0, BUF_TMP1, 512u, /*__FEATURES_NORM_W__*/u, /*__FEATURES_NORM_B__*/u, lane);
    prediction_linear_tmp1(BUF_X_SILU, 512u, CHANNELS, /*__FEATURES_OUTPUT_W__*/u, /*__FEATURES_OUTPUT_B__*/u, lane);

    var local_layer = 0u;
    loop {
        if (local_layer >= 3u) { break; }
        run_observational_layer(
            0u, local_layer, local_layer, 3u,
            prediction_state_slots[row * 5u], lane,
        );
        local_layer += 1u;
    }
    local_layer = 0u;
    loop {
        if (local_layer >= 4u) { break; }
        run_observational_layer(
            1u, 3u + local_layer, local_layer, 4u,
            prediction_state_slots[row * 5u + 1u], lane,
        );
        local_layer += 1u;
    }
    local_layer = 0u;
    loop {
        if (local_layer >= 2u) { break; }
        run_observational_layer(
            2u, 7u + local_layer, local_layer, 2u,
            prediction_state_slots[row * 5u + 2u], lane,
        );
        local_layer += 1u;
    }
    local_layer = 0u;
    loop {
        if (local_layer >= 3u) { break; }
        run_observational_layer(
            3u, 9u + local_layer, local_layer, 3u,
            prediction_state_slots[row * 5u + 3u], lane,
        );
        local_layer += 1u;
    }
    local_layer = 0u;
    loop {
        if (local_layer >= 4u) { break; }
        run_observational_layer(
            4u, 12u + local_layer, local_layer, 4u,
            prediction_state_slots[row * 5u + 4u], lane,
        );
        local_layer += 1u;
    }

    layer_norm(BUF_X, BUF_NORM, CHANNELS, /*__PREHEAD_W__*/u, /*__PREHEAD_B__*/u, lane);
    prediction_linear_norm(BUF_TMP0_RELU, CHANNELS, 512u, /*__HEAD_P_W__*/u, /*__HEAD_P_B__*/u, lane);
    linear_tmp0(BUF_TMP1, 512u, 1u, /*__PASS_LINEAR_W__*/u, /*__PASS_LINEAR_B__*/u, lane);
    if (lane == 0u) {
        probabilities[row] = sigmoid(tmp1[0]);
    }
}

/*__SHARED_PREDICTION_FUNCTIONS__*/
