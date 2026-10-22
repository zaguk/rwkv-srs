// Shader implementation of the central state_precision.rs policy.
// Portable IEEE binary16 round-to-nearest, ties-to-even. pack2x16float's
// rounding is adapter-dependent (the qualified AMD Vulkan path truncates),
// which would make CPU/GPU state storage follow different trajectories.
// All neural arithmetic stays f32; only this storage conversion uses integers.
fn fp16_storage_bits(value: f32) -> u32 {
    let bits = bitcast<u32>(value);
    let sign = (bits >> 16u) & 0x8000u;
    let exponent = (bits >> 23u) & 0xffu;
    let fraction = bits & 0x7fffffu;
    if (exponent == 255u) {
        return sign | select(0x7e00u, 0x7c00u, fraction == 0u);
    }
    if (exponent >= 143u) { return sign | 0x7c00u; }
    if (exponent < 102u) { return sign; }
    if (exponent < 113u) {
        let significand = fraction | 0x800000u;
        let shift = 126u - exponent;
        let bias = (1u << (shift - 1u)) - 1u;
        let rounded = (significand + bias + ((significand >> shift) & 1u)) >> shift;
        return sign | rounded;
    }
    let rounded_fraction = fraction + 0xfffu + ((fraction >> 13u) & 1u);
    return sign | (((exponent - 112u) << 10u) + (rounded_fraction >> 13u));
}

fn pack_fp16_storage(values: vec2<f32>) -> u32 {
    return fp16_storage_bits(values.x) | (fp16_storage_bits(values.y) << 16u);
}
