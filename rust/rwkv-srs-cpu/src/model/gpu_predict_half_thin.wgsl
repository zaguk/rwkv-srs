// /*__GROUP_WORD__*/ contiguous subgroup lanes own the /*__PARTIAL_DESCRIPTION__*/ partial accumulators
// for one output. Both rows still reuse each weight. The caller limits this
// helper to <=/*__OUTPUT_LIMIT__*/ outputs and input widths divisible by /*__DIVISOR_WORD__*/, so no output
// stripes or extra workgroup scratch are needed. Inactive output groups still
// execute every shuffle and the final barrier.
fn half_thin_linear_/*__NAME__*/(
    output: u32,
    input_dim: u32,
    output_dim: u32,
    weight_offset: u32,
    bias_offset: u32,
) {
    let output_index = half_head_lane / /*__PARTIALS__*/u;
    let partial = half_head_lane % /*__PARTIALS__*/u;
    var sum0: Math = 0.0;
    var sum1: Math = 0.0;
    if (output_index < output_dim) {
        if (partial == 0u && bias_offset != INVALID_SLOT) {
            let bias = Math(model_weights[bias_offset + output_index]);
            sum0 = bias;
            sum1 = bias;
        }
        var input_index = partial;
        loop {
            if (input_index - partial + /*__UNROLL_SPAN__*/u > input_dim) { break; }
            {
                let packed_offset = weight_offset
                    + /*__INPUT_BLOCK__*/ * output_dim
                    + output_index * 4u + /*__COORDINATE__*/;
                let weight = Math(model_weights[packed_offset]);
                sum0 += matrix_product(/*__VALUES__*/[/*__BASE0__*/ + input_index], weight);
                sum1 += matrix_product(/*__VALUES__*/[/*__BASE1__*/ + input_index], weight);
                input_index += /*__PARTIALS__*/u;
            }
            {
                let packed_offset = weight_offset
                    + /*__INPUT_BLOCK__*/ * output_dim
                    + output_index * 4u + /*__COORDINATE__*/;
                let weight = Math(model_weights[packed_offset]);
                sum0 += matrix_product(/*__VALUES__*/[/*__BASE0__*/ + input_index], weight);
                sum1 += matrix_product(/*__VALUES__*/[/*__BASE1__*/ + input_index], weight);
                input_index += /*__PARTIALS__*/u;
            }
            {
                let packed_offset = weight_offset
                    + /*__INPUT_BLOCK__*/ * output_dim
                    + output_index * 4u + /*__COORDINATE__*/;
                let weight = Math(model_weights[packed_offset]);
                sum0 += matrix_product(/*__VALUES__*/[/*__BASE0__*/ + input_index], weight);
                sum1 += matrix_product(/*__VALUES__*/[/*__BASE1__*/ + input_index], weight);
                input_index += /*__PARTIALS__*/u;
            }
            {
                let packed_offset = weight_offset
                    + /*__INPUT_BLOCK__*/ * output_dim
                    + output_index * 4u + /*__COORDINATE__*/;
                let weight = Math(model_weights[packed_offset]);
                sum0 += matrix_product(/*__VALUES__*/[/*__BASE0__*/ + input_index], weight);
                sum1 += matrix_product(/*__VALUES__*/[/*__BASE1__*/ + input_index], weight);
                input_index += /*__PARTIALS__*/u;
            }
        }
        loop {
            if (input_index >= input_dim) { break; }
            let packed_offset = weight_offset
                + /*__INPUT_BLOCK__*/ * output_dim
                + output_index * 4u + /*__COORDINATE__*/;
            let weight = Math(model_weights[packed_offset]);
            sum0 += matrix_product(/*__VALUES__*/[/*__BASE0__*/ + input_index], weight);
            sum1 += matrix_product(/*__VALUES__*/[/*__BASE1__*/ + input_index], weight);
            input_index += /*__PARTIALS__*/u;
        }
    }
    // /*__REDUCTION_DESCRIPTION__*/
    sum0 += Math(subgroupShuffleXor(f32(sum0), 1u));
    sum1 += Math(subgroupShuffleXor(f32(sum1), 1u));
    sum0 += Math(subgroupShuffleXor(f32(sum0), 2u));
    sum1 += Math(subgroupShuffleXor(f32(sum1), 2u));
/*__EXTRA_REDUCTION__*/    if (partial == 0u && output_index < output_dim) {
        shared_set_scratch_value(output, 0u, output_index, sum0);
        shared_set_scratch_value(output, 1u, output_index, sum1);
    }
    workgroupBarrier();
}
