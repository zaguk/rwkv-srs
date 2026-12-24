// The two-row kernel's layer normalization for half arithmetic, with its
// statistics in FP32: see gpu_predict_half_norm.wgsl. Each row owns
// REDUCTION_LANES of the kernel's lanes and as many reduction partials.
fn shared_layer_norm(
    input: u32,
    output: u32,
    count: u32,
    weight_offset: u32,
    bias_offset: u32,
    lane: u32,
) {
    let slot = lane / REDUCTION_LANES;
    let reduction_lane = lane % REDUCTION_LANES;
    let partials = slot * REDUCTION_LANES;
    var sum: f32 = 0.0;
    var index = reduction_lane;
    loop {
        if (index >= count) { break; }
        sum += f32(shared_scratch_value(input, slot, index));
        index += REDUCTION_LANES;
    }
    half_norm_partials[partials + reduction_lane] = sum;
    workgroupBarrier();
    var stride = REDUCTION_LANES / 2u;
    loop {
        if (stride == 0u) { break; }
        if (reduction_lane < stride) {
            half_norm_partials[partials + reduction_lane] +=
                half_norm_partials[partials + reduction_lane + stride];
        }
        workgroupBarrier();
        stride >>= 1u;
    }
    let mean = half_norm_partials[partials] / f32(count);
    // A row's reduction may span multiple hardware waves. Finish every
    // read of its mean before reusing the shared reduction slots.
    workgroupBarrier();

    var variance_sum: f32 = 0.0;
    index = reduction_lane;
    loop {
        if (index >= count) { break; }
        let centered = f32(shared_scratch_value(input, slot, index)) - mean;
        variance_sum += centered * centered;
        index += REDUCTION_LANES;
    }
    half_norm_partials[partials + reduction_lane] = variance_sum;
    workgroupBarrier();
    stride = REDUCTION_LANES / 2u;
    loop {
        if (stride == 0u) { break; }
        if (reduction_lane < stride) {
            half_norm_partials[partials + reduction_lane] +=
                half_norm_partials[partials + reduction_lane + stride];
        }
        workgroupBarrier();
        stride >>= 1u;
    }
    let inverse_std = inverseSqrt(half_norm_partials[partials] / f32(count) + 0.00001);
    index = reduction_lane;
    loop {
        if (index >= count) { break; }
        // The normalized value is at most sqrt(count) times its weight, plus
        // its bias: it fits a half.
        shared_set_scratch_value(
            output,
            slot,
            index,
            Math(
                (f32(shared_scratch_value(input, slot, index)) - mean) * inverse_std
                    * model_metadata.normalization_weights[weight_offset + index]
                    + f32(model_weights[bias_offset + index]),
            ),
        );
        index += REDUCTION_LANES;
    }
    workgroupBarrier();
}
