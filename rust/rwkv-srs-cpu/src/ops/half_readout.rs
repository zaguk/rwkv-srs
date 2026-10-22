//! Half-storage prediction readout with FP32 calculation and runtime ISA guards.

use super::*;

// Default-on only within the existing FP16 observational path. Keep independent
// diagnostic opt-outs without changing the public FP32 state-storage default.
fn configured(name: &str) -> bool {
    configured_value(std::env::var(name).ok().as_deref())
}

fn configured_value(value: Option<&str>) -> bool {
    value
        .map(|value| {
            matches!(
                value.trim().to_ascii_lowercase().as_str(),
                "1" | "true" | "yes" | "on"
            )
        })
        .unwrap_or(true)
}

pub(crate) fn enabled() -> bool {
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    {
        configured("RWKV_SRS_CPU_FAST_HALF_READOUT")
            && !simd_disabled()
            && matches!(cpu_simd_kernel(true), CpuSimdKernel::Avx2Fma)
            && std::is_x86_feature_detected!("f16c")
            // Forced skipping already has a specialized FP32 route. Keep its
            // existing arithmetic rather than applying the exact half loader.
            && !lightning_skip_deformation_configured()
            // Keep tensor-based fallback routes on the existing FP32 input
            // contract when individual native optimizations are disabled.
            && !native_linear_simd_disabled()
            && native_time_mixer_lerp_projection_values_scratch_enabled()
            && native_time_mixer_lerp_projection_scratch_enabled()
            && native_time_mixer_v_mix_values_scratch_enabled()
            && native_time_mixer_v_mix_enabled()
            && native_time_mixer_post_lora_scratch_enabled()
            && native_time_mixer_lora_decay_scratch_enabled()
            && native_time_mixer_middle_output_scratch_enabled()
            && native_time_mixer_output_enabled()
            && native_time_mixer_group_output_scratch_enabled()
            && native_time_mixer_layer0_v_values_scratch_enabled()
            && native_time_mixer_middle_all_values_scratch_enabled()
    }
    #[cfg(not(any(target_arch = "x86", target_arch = "x86_64")))]
    {
        false
    }
}

pub(crate) struct HalfTensorData<'a> {
    storage: std::sync::RwLockReadGuard<'a, Storage>,
    start: usize,
    end: usize,
}

impl<'a> HalfTensorData<'a> {
    pub(crate) fn try_new(tensor: &'a Tensor) -> Result<Option<Self>> {
        if tensor.dtype() != candle_core::DType::F16 || !tensor.device().is_cpu() {
            return Ok(None);
        }
        let Some((start, end)) = tensor.layout().contiguous_offsets() else {
            return Ok(None);
        };
        let (storage, _) = tensor.storage_and_layout();
        if let Storage::Cpu(cpu) = &*storage {
            let _ = &cpu.as_slice::<half::f16>()?[start..end];
        } else {
            return Ok(None);
        }
        Ok(Some(Self {
            storage,
            start,
            end,
        }))
    }

    pub(crate) fn as_slice(&self) -> Result<&[half::f16]> {
        match &*self.storage {
            Storage::Cpu(cpu) => Ok(&cpu.as_slice::<half::f16>()?[self.start..self.end]),
            _ => bail!("half recurrence requires CPU storage"),
        }
    }
}

#[allow(clippy::too_many_arguments)]
pub(super) fn readout_batch(
    state: &[half::f16],
    out: &mut [f32],
    r: &[f32],
    k: &[f32],
    v: &[f32],
    w: &[f32],
    a: &[f32],
    k_deformed: &[f32],
    heads: usize,
    head_size: usize,
) -> usize {
    if out.is_empty() {
        return 0;
    }
    let channels = heads * head_size;
    debug_assert_eq!(state.len(), out.len() * head_size);
    debug_assert!([r, k, v, w, a, k_deformed]
        .iter()
        .all(|values| values.len() == out.len()));
    // Evaluate on the calling prediction thread, before dispatching Rayon work.
    // A different runtime's processing thread must never inherit this mode.
    let algebraic = lightning_recurrence_local_active()
        && head_size <= ALGEBRAIC_WKV_STACK_HEAD_SIZE_CAP
        && configured("RWKV_SRS_CPU_FAST_HALF_ALGEBRAIC")
        && lightning_algebraic_wkv_enabled();
    let read_row = |batch: usize, destination: &mut [f32]| {
        for head in 0..heads {
            let base = (batch * heads + head) * head_size;
            if algebraic {
                #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
                // SAFETY: same checked ISA and bounded operand shapes as the
                // exact row kernel; this writes only the prediction output.
                unsafe {
                    output_head_algebraic(
                        &state[base * head_size..(base + head_size) * head_size],
                        &mut destination[head * head_size..(head + 1) * head_size],
                        &r[base..base + head_size],
                        &k[base..base + head_size],
                        &v[base..base + head_size],
                        &w[base..base + head_size],
                        &a[base..base + head_size],
                        &k_deformed[base..base + head_size],
                    );
                }
                #[cfg(not(any(target_arch = "x86", target_arch = "x86_64")))]
                unreachable!("half readout is unavailable on this architecture");
                continue;
            }
            for row in 0..head_size {
                let state_base = base * head_size + row * head_size;
                #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
                // SAFETY: the input gate checks AVX2/FMA/F16C, shape validation
                // bounds every slice, and the kernel never writes state.
                unsafe {
                    destination[head * head_size + row] = output_row(
                        &state[state_base..state_base + head_size],
                        &r[base..base + head_size],
                        &k[base..base + head_size],
                        v[base + row],
                        &w[base..base + head_size],
                        &a[base..base + head_size],
                        &k_deformed[base..base + head_size],
                    );
                }
                #[cfg(not(any(target_arch = "x86", target_arch = "x86_64")))]
                unreachable!("half readout is unavailable on this architecture");
            }
        }
    };
    if out.len() > channels {
        out.par_chunks_mut(channels)
            .enumerate()
            .for_each_recurrence(|(batch, row)| read_row(batch, row));
    } else {
        read_row(0, out);
    }
    if algebraic {
        out.len()
    } else {
        0
    }
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[allow(clippy::too_many_arguments)]
#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn output_head_algebraic(
    state: &[half::f16],
    out: &mut [f32],
    r: &[f32],
    k: &[f32],
    v: &[f32],
    w: &[f32],
    a: &[f32],
    k_deformed: &[f32],
) {
    let width = out.len();
    debug_assert!(width <= ALGEBRAIC_WKV_STACK_HEAD_SIZE_CAP);
    let mut query = [0.0f32; ALGEBRAIC_WKV_STACK_HEAD_SIZE_CAP];
    let query = &mut query[..width];
    let key_readout = prepare_algebraic_query_avx2_fma(query, r, k, w, a, k_deformed);
    let direct_sum =
        recurrence_direct_horizontal_sum_enabled() && fast_avx2_horizontal_sum_enabled();
    half_matrix_readout_avx2_fma::<true>(state, out, query, v, key_readout, direct_sum);
}

/// Shared half-storage / FP32 matrix readout. V1 retains its configured
/// recurrence reduction; V5o uses its fixed left-to-right lane reduction and
/// must never initialize or consult V1's process-wide arithmetic profile.
///
/// # Safety
/// The caller must check AVX2/FMA/F16C and provide a square `out.len()` state
/// matrix with matching query/value vectors. No state is written.
#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "avx2,fma,f16c")]
pub(crate) unsafe fn half_matrix_readout_avx2_fma<const USE_V1_REDUCTION: bool>(
    state: &[half::f16],
    out: &mut [f32],
    query: &[f32],
    v: &[f32],
    key_readout: f32,
    direct_sum: bool,
) {
    let width = out.len();
    debug_assert_eq!(state.len(), width * width);
    debug_assert_eq!(query.len(), width);
    debug_assert_eq!(v.len(), width);
    for row in 0..width {
        let state_row = &state[row * width..(row + 1) * width];
        let mut accumulator = x86_arch::_mm256_setzero_ps();
        let mut index = 0;
        while index + 8 <= width {
            let values = x86_arch::_mm256_cvtph_ps(x86_arch::_mm_loadu_si128(
                state_row.as_ptr().add(index).cast(),
            ));
            accumulator = x86_arch::_mm256_fmadd_ps(
                values,
                x86_arch::_mm256_loadu_ps(query.as_ptr().add(index)),
                accumulator,
            );
            index += 8;
        }
        let mut value = if USE_V1_REDUCTION {
            horizontal_sum_avx2_recurrence(accumulator, direct_sum)
        } else {
            let mut lanes = [0.0f32; 8];
            x86_arch::_mm256_storeu_ps(lanes.as_mut_ptr(), accumulator);
            lanes.into_iter().sum::<f32>()
        };
        while index < width {
            value += state_row[index].to_f32() * query[index];
            index += 1;
        }
        out[row] = value + v[row] * key_readout;
    }
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[allow(clippy::too_many_arguments)]
#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn output_row(
    state_row: &[half::f16],
    r_vector: &[f32],
    k_vector: &[f32],
    value: f32,
    w_vector: &[f32],
    a_vector: &[f32],
    k_deformed_vector: &[f32],
) -> f32 {
    let load = |index| {
        x86_arch::_mm256_cvtph_ps(x86_arch::_mm_loadu_si128(
            state_row.as_ptr().add(index).cast(),
        ))
    };
    let mut deformation_acc = x86_arch::_mm256_setzero_ps();
    let mut index = 0usize;
    while index + 8 <= state_row.len() {
        let state = load(index);
        let k_deformed = x86_arch::_mm256_loadu_ps(k_deformed_vector.as_ptr().add(index));
        deformation_acc = x86_arch::_mm256_fmadd_ps(state, k_deformed, deformation_acc);
        index += 8;
    }
    let use_direct_sum =
        recurrence_direct_horizontal_sum_enabled() && fast_avx2_horizontal_sum_enabled();
    let mut deformation_left = horizontal_sum_avx2_recurrence(deformation_acc, use_direct_sum);
    while index < state_row.len() {
        deformation_left += state_row[index].to_f32() * k_deformed_vector[index];
        index += 1;
    }
    let deformation_left_scalar = deformation_left;
    let skip_deformation = lightning_deformation_left_threshold()
        .map(|threshold| deformation_left_scalar.abs() <= threshold)
        .unwrap_or(false);
    let reuse_deformed_key = recurrence_reuse_deformed_key_values_enabled();
    let deformation_left = x86_arch::_mm256_set1_ps(deformation_left_scalar);
    let value_scalar = value;
    let value = x86_arch::_mm256_set1_ps(value_scalar);
    let mut output_acc = x86_arch::_mm256_setzero_ps();
    index = 0;
    while index + 8 <= state_row.len() {
        let state = load(index);
        let r = x86_arch::_mm256_loadu_ps(r_vector.as_ptr().add(index));
        let k = x86_arch::_mm256_loadu_ps(k_vector.as_ptr().add(index));
        let w = x86_arch::_mm256_loadu_ps(w_vector.as_ptr().add(index));
        let state_decay = x86_arch::_mm256_mul_ps(state, w);
        let next = if skip_deformation {
            x86_arch::_mm256_fmadd_ps(value, k, state_decay)
        } else {
            let deformed_key = if reuse_deformed_key {
                k
            } else {
                let a = x86_arch::_mm256_loadu_ps(a_vector.as_ptr().add(index));
                let k_deformed = x86_arch::_mm256_loadu_ps(k_deformed_vector.as_ptr().add(index));
                x86_arch::_mm256_mul_ps(a, k_deformed)
            };
            let deformation = x86_arch::_mm256_mul_ps(deformation_left, deformed_key);
            x86_arch::_mm256_fmadd_ps(value, k, x86_arch::_mm256_sub_ps(state_decay, deformation))
        };
        output_acc = x86_arch::_mm256_fmadd_ps(next, r, output_acc);
        index += 8;
    }
    let mut output = horizontal_sum_avx2_recurrence(output_acc, use_direct_sum);
    while index < state_row.len() {
        let state = state_row[index].to_f32();
        let next = if skip_deformation {
            state * w_vector[index] + value_scalar * k_vector[index]
        } else {
            let deformed_key = if reuse_deformed_key {
                k_vector[index]
            } else {
                a_vector[index] * k_deformed_vector[index]
            };
            state * w_vector[index] - deformation_left_scalar * deformed_key
                + value_scalar * k_vector[index]
        };
        output += next * r_vector[index];
        index += 1;
    }
    output
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn half_readout_defaults_on_with_explicit_opt_out() {
        assert!(configured_value(None));
        assert!(configured_value(Some("1")));
        assert!(configured_value(Some("true")));
        assert!(!configured_value(Some("0")));
        assert!(!configured_value(Some("false")));
        assert!(!configured_value(Some("invalid")));
    }

    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    #[test]
    fn algebraic_half_loads_match_existing_fp32_algebraic_head() {
        if !custom_avx2_fma_available() || !std::is_x86_feature_detected!("f16c") {
            return;
        }
        let finite = (0..=u16::MAX)
            .map(half::f16::from_bits)
            .filter(|value| value.is_finite())
            .collect::<Vec<_>>();
        for width in [1, 7, 8, 9, 31, 32, 33, 64] {
            let vectors = (0..6)
                .map(|v| {
                    (0..width)
                        .map(|i| ((i * 7 + v * 13) as f32 - 31.0) / 251.0)
                        .collect::<Vec<_>>()
                })
                .collect::<Vec<_>>();
            for chunk in finite.chunks(width * width) {
                let mut state = vec![half::f16::ZERO; width * width];
                state[..chunk.len()].copy_from_slice(chunk);
                let widened = state.iter().map(|value| value.to_f32()).collect::<Vec<_>>();
                let mut expected = vec![0.0; width];
                let mut actual = vec![0.0; width];
                // SAFETY: ISA checked above; width is bounded and all slices
                // have exactly the validated head/matrix dimensions.
                unsafe {
                    timestep_output_head_algebraic_avx2_fma(
                        &widened,
                        &mut expected,
                        &vectors[0],
                        &vectors[1],
                        &vectors[2],
                        &vectors[3],
                        &vectors[4],
                        &vectors[5],
                    );
                    output_head_algebraic(
                        &state,
                        &mut actual,
                        &vectors[0],
                        &vectors[1],
                        &vectors[2],
                        &vectors[3],
                        &vectors[4],
                        &vectors[5],
                    );
                }
                assert_eq!(
                    actual.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                    expected.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                    "width={width}"
                );
            }
        }
    }

    #[test]
    fn empty_batch_does_not_enter_an_isa_kernel() {
        readout_batch(&[], &mut [], &[], &[], &[], &[], &[], &[], 4, 32);
    }

    #[test]
    fn half_storage_guards_offsets_and_rejects_strides() -> Result<()> {
        let full = Tensor::from_vec(
            (0..24)
                .map(|index| half::f16::from_f32(index as f32))
                .collect::<Vec<_>>(),
            (2, 3, 4),
            &Device::Cpu,
        )?;
        let offset = full.narrow(0, 1, 1)?;
        let data = HalfTensorData::try_new(&offset)?.unwrap();
        assert_eq!(
            data.as_slice()?
                .iter()
                .map(|value| value.to_f32())
                .collect::<Vec<_>>(),
            (12..24).map(|index| index as f32).collect::<Vec<_>>()
        );
        assert!(HalfTensorData::try_new(&full.transpose(1, 2)?)?.is_none());
        assert!(HalfTensorData::try_new(&full.to_dtype(candle_core::DType::F32)?)?.is_none());
        Ok(())
    }

    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    #[test]
    fn fused_loads_match_fp32_for_all_finite_half_values_and_tails() {
        if !custom_avx2_fma_available() || !std::is_x86_feature_detected!("f16c") {
            return;
        }
        let finite = (0..=u16::MAX)
            .map(half::f16::from_bits)
            .filter(|value| value.is_finite())
            .collect::<Vec<_>>();
        for width in [1, 7, 8, 9, 31, 32, 33, 64, 65] {
            let vectors = (0..5)
                .map(|v| {
                    (0..width)
                        .map(|i| ((i * 7 + v * 13) as f32 - 31.0) / 251.0)
                        .collect::<Vec<_>>()
                })
                .collect::<Vec<_>>();
            for state in finite.chunks(width) {
                let len = state.len();
                let widened = state.iter().map(|value| value.to_f32()).collect::<Vec<_>>();
                // SAFETY: features checked above and all operand slices match.
                let (expected, actual) = unsafe {
                    (
                        timestep_output_row_avx2_fma(
                            &widened,
                            &vectors[0][..len],
                            &vectors[1][..len],
                            0.137,
                            &vectors[2][..len],
                            &vectors[3][..len],
                            &vectors[4][..len],
                        ),
                        output_row(
                            state,
                            &vectors[0][..len],
                            &vectors[1][..len],
                            0.137,
                            &vectors[2][..len],
                            &vectors[3][..len],
                            &vectors[4][..len],
                        ),
                    )
                };
                assert_eq!(
                    actual.to_bits(),
                    expected.to_bits(),
                    "width={width}, first={:04x}",
                    state[0].to_bits()
                );
            }
        }
    }
}
