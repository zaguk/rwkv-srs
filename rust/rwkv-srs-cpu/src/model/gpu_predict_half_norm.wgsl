// Normalization statistics of the half-arithmetic kernels, taken in FP32.
//
// A half holds no finite value above 65504, so the square of a centered value
// of 256 or more is infinite, and with it the variance: the normalization then
// returns its bias for every channel and the kernel a constant probability.
// Scaling before squaring avoids that only while the compiler keeps the order
// of the two multiplications, which WGSL cannot demand and which neither
// SPIR-V nor DXIL (whose half operations all carry fast-math flags) promises.
// Squares and sums of halves cannot overflow FP32 in any order, so the sums,
// the mean and the variance are taken in FP32 here and only results that fit a
// half are converted back. The generator swaps these functions in for every
// half-arithmetic kernel except the f16-legacy-norm control; FP32-arithmetic
// kernels keep the template's text.

// A row's reduction partials. The half scratch arrays take half the bytes the
// predictor's workgroup storage accounting charges for them, which leaves
// room for these.
var<workgroup> half_norm_partials: array<f32, /*__HALF_NORM_PARTIALS__*/>;

// The probability a row reports when the statistics of its final
// normalization are not finite numbers: a half overflowed somewhere before it.
// The head's ReLU would turn such a row into a plausible constant; no caller
// accepts this value, so the predictor rejects the call instead.
const HALF_NORM_FAULT: f32 = -1.0;

// Whether an FP32 value is infinite or not a number, read from its bits: a
// compiler that assumes finite arithmetic cannot remove this test. Applied to
// a normalization's sum of squared deviations it tells whether any input was.
fn half_norm_statistic_fault(value: f32) -> bool {
    return (bitcast<u32>(value) & 0x7f800000u) == 0x7f800000u;
}

// The mean of HEAD_SIZE consecutive values of `extra` and the reciprocal of
// their standard deviation, as the group normalization defines them.
fn half_group_statistics(first: u32) -> vec2<f32> {
    var sum: f32 = 0.0;
    var index = 0u;
    loop {
        if (index >= HEAD_SIZE) { break; }
        sum += f32(extra[first + index]);
        index += 1u;
    }
    let mean = sum / f32(HEAD_SIZE);
    var variance: f32 = 0.0;
    index = 0u;
    loop {
        if (index >= HEAD_SIZE) { break; }
        let centered = f32(extra[first + index]) - mean;
        variance += centered * centered;
        index += 1u;
    }
    return vec2<f32>(mean, inverseSqrt(variance / f32(HEAD_SIZE) + 0.00064));
}

// The Euclidean norms of a head's HEAD_SIZE keys and values in `tmp0`, with
// the template's floor.
fn half_kv_norms(k_first: u32, v_first: u32) -> vec2<f32> {
    var key_squares: f32 = 0.0;
    var value_squares: f32 = 0.0;
    var index = 0u;
    loop {
        if (index >= HEAD_SIZE) { break; }
        let key = f32(tmp0[k_first + index]);
        let value = f32(tmp0[v_first + index]);
        key_squares += key * key;
        value_squares += value * value;
        index += 1u;
    }
    return vec2<f32>(
        max(sqrt(key_squares), 0.000000059604645),
        max(sqrt(value_squares), 0.000000059604645),
    );
}

fn layer_norm(
    input: u32,
    output: u32,
    count: u32,
    weight_offset: u32,
    bias_offset: u32,
    lane: u32,
) {
    let partials = row_in_group * REDUCTION_LANES;
    var index = lane;
    if (lane < REDUCTION_LANES) {
        var sum: f32 = 0.0;
        loop {
            if (index >= count) { break; }
            sum += f32(scratch_value(input, index));
            index += REDUCTION_LANES;
        }
        half_norm_partials[partials + lane] = sum;
    }
    workgroupBarrier();
    var stride = REDUCTION_LANES / 2u;
    loop {
        if (stride == 0u) { break; }
        if (lane < stride) {
            half_norm_partials[partials + lane] += half_norm_partials[partials + lane + stride];
        }
        workgroupBarrier();
        stride >>= 1u;
    }
    let mean = half_norm_partials[partials] / f32(count);
    // Every invocation must capture the mean before reduction lanes reuse
    // its shared slot for variance. Separate waves are not lockstep.
    workgroupBarrier();

    if (lane < REDUCTION_LANES) {
        var variance_sum: f32 = 0.0;
        index = lane;
        loop {
            if (index >= count) { break; }
            let centered = f32(scratch_value(input, index)) - mean;
            variance_sum += centered * centered;
            index += REDUCTION_LANES;
        }
        half_norm_partials[partials + lane] = variance_sum;
    }
    workgroupBarrier();
    stride = REDUCTION_LANES / 2u;
    loop {
        if (stride == 0u) { break; }
        if (lane < stride) {
            half_norm_partials[partials + lane] += half_norm_partials[partials + lane + stride];
        }
        workgroupBarrier();
        stride >>= 1u;
    }
    let inverse_std = inverseSqrt(half_norm_partials[partials] / f32(count) + 0.00001);
    index = lane;
    loop {
        if (index >= count) { break; }
        // The normalized value is at most sqrt(count) times its weight, plus
        // its bias: it fits a half.
        set_scratch_value(
            output,
            index,
            Math(
                (f32(scratch_value(input, index)) - mean) * inverse_std
                    * model_metadata.normalization_weights[weight_offset + index]
                    + f32(model_weights[bias_offset + index]),
            ),
        );
        index += LANES_PER_ROW;
    }
    workgroupBarrier();
}
