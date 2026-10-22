//! Exact FP32/BF16 calendar encoding shared by binary model features.

const DAY_PERIODS: [i64; 7] = [3, 7, 30, 100, 365, 3_650, 36_500];

pub(crate) fn append_relative_day_features(
    output: &mut [f32],
    relative_day: i64,
    first_relative_day: i64,
    baselines: &[i64; DAY_PERIODS.len()],
) -> Result<(), String> {
    if output.len() != DAY_PERIODS.len() * 4 {
        return Err("binary-model relative-day output has the wrong width".to_string());
    }
    for (index, (period, baseline)) in DAY_PERIODS.into_iter().zip(*baselines).enumerate() {
        if !(0..period).contains(&baseline) {
            return Err(format!(
                "binary-model relative-day baseline {baseline} is outside period {period}"
            ));
        }
        // The reference performs this portion in Torch FP32 before the BF16
        // cast, unlike the timestamp overlay's NumPy FP64 arithmetic.
        let frequency = (2.0 * std::f64::consts::PI / period as f64) as f32;
        let current_day = baseline
            .checked_add(relative_day)
            .ok_or_else(|| "binary-model relative-day phase offset overflow".to_string())?;
        let first_day = baseline
            .checked_add(first_relative_day)
            .ok_or_else(|| "binary-model first-relative-day phase offset overflow".to_string())?;
        let current_phase = frequency * current_day.rem_euclid(period) as f32;
        let first_phase = frequency * first_day.rem_euclid(period) as f32;
        let offset = index * 4;
        output[offset] = half::bf16::from_f32(current_phase.sin()).to_f32();
        output[offset + 1] = half::bf16::from_f32(current_phase.cos()).to_f32();
        output[offset + 2] = half::bf16::from_f32(first_phase.sin()).to_f32();
        output[offset + 3] = half::bf16::from_f32(first_phase.cos()).to_f32();
    }
    Ok(())
}
