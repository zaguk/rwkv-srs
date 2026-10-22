// Experimental cooperative 32-channel head normalization. The entry point
// assigns half_head_lane from explicit subgroup builtins, independently of
// local-invocation ordering. Supported subgroup widths divide 128 and are >=32.
var<private> half_head_lane: u32;

fn half_head_sum32(value: Math) -> Math {
    var sum = value;
    // Widening transports the exactly representable half value through
    // portable 32-bit shuffles; every addition still rounds in Math=f16.
    sum += Math(subgroupShuffleXor(f32(sum), 16u));
    sum += Math(subgroupShuffleXor(f32(sum), 8u));
    sum += Math(subgroupShuffleXor(f32(sum), 4u));
    sum += Math(subgroupShuffleXor(f32(sum), 2u));
    sum += Math(subgroupShuffleXor(f32(sum), 1u));
    return sum;
}

fn half_shared_group_norm_and_bonus(layer_info: LayerMeta) {
    let channel = half_head_lane;
    var slot = 0u;
    loop {
        if (slot >= SHARED_ROWS) { break; }
        let row_large_base = slot * LARGE_STRIDE;
        let row_extra_base = slot * EXTRA_STRIDE;
        let out_index = row_extra_base + OUT_OFFSET + channel;
        let original = extra[out_index];
        let mean = half_head_sum32(original) / Math(HEAD_SIZE);
        let centered = original - mean;
        let scaled = centered * inverseSqrt(Math(HEAD_SIZE));
        let variance = half_head_sum32(scaled * scaled);
        let inverse_std = inverseSqrt(variance + 0.00064);
        let normalized = centered * inverse_std
            * normalization_weight(layer_info.gn_w + channel)
            + Math(model_weights[layer_info.gn_b + channel]);
        let bonus = half_head_sum32(bounded_product3(
            tmp0[row_large_base + R_OFFSET + channel],
            Math(model_weights[layer_info.bonus + channel]),
            tmp0[row_large_base + K_OFFSET + channel],
        ));
        extra[out_index] = extra[row_extra_base + G_OFFSET + channel]
            * (normalized + bonus * tmp0[row_large_base + V_OFFSET + channel]);
        slot += 1u;
    }
    workgroupBarrier();
}
