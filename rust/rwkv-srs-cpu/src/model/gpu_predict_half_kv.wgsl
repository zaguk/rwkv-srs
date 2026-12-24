// Opt-in half-only K/V normalization and read-only query preparation. Each
// contiguous 32-lane subgroup segment owns one head; no recurrent state writes.
fn shared_normalize_kv(lane: u32) {
    let channel = half_head_lane;
    let head = channel / HEAD_SIZE;
    var slot = 0u;
    loop {
        if (slot >= SHARED_ROWS) { break; }
        let row_large_base = slot * LARGE_STRIDE;
        let row_small_base = slot * SMALL_STRIDE;
        let row_extra_base = slot * EXTRA_STRIDE;
        let k_index = row_large_base + K_OFFSET + channel;
        let v_index = row_large_base + V_OFFSET + channel;
        let k = tmp0[k_index];
        let v = tmp0[v_index];
        // Squares and their sums in FP32 (gpu_predict_half_norm.wgsl).
        let k_norm = Math(max(
            sqrt(half_head_statistic_sum32(f32(k) * f32(k))),
            0.000000059604645,
        ));
        let v_norm = Math(max(
            sqrt(half_head_statistic_sum32(f32(v) * f32(v))),
            0.000000059604645,
        ));
        let k_scale = extra[row_extra_base + AUX_OFFSET + head];
        let v_scale = extra[row_extra_base + AUX_OFFSET + HEADS + head];
        let deformed = k / k_norm * k_scale;
        let deformed_key = deformed * tmp1[row_large_base + A_OFFSET + channel];
        let readout = tmp0[row_large_base + R_OFFSET + channel];
        let key_readout = half_head_sum32(bounded_product2(deformed_key, readout));
        norm_values[row_small_base + channel] = deformed;
        tmp0[k_index] = deformed_key;
        tmp0[v_index] = v / v_norm * v_scale;
        let query_index = row_large_base + D_OFFSET + channel;
        tmp1[query_index] = bounded_product2(tmp1[query_index], readout)
            - key_readout * deformed;
        if (channel % HEAD_SIZE == 0u) {
            // Do not overwrite K/V scales while other lanes may still read
            // them. This distinct, dead AUX region avoids an extra barrier.
            extra[row_extra_base + AUX_OFFSET + 2u * HEADS + head] = key_readout;
        }
        slot += 1u;
    }
    workgroupBarrier();
}
