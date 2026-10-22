//! Projection of the 149 stored feature values into the 275 model inputs.
//! Raw history reconstruction is kept separate from this exact encoding step.

use anyhow::{bail, Result};
use half::bf16;

use super::weights::INPUT_WIDTH;

pub(crate) const STORED_WIDTH: usize = 149;
const SPLIT_CLOCKS: [usize; 18] = [
    0, 1, 2, 3, 4, 5, 6, 7, 16, 17, 20, 21, 24, 25, 44, 45, 46, 47,
];
// Scheduler state, redundant history validity flags, cumulative user summaries.
const OMITTED: [usize; 6] = [22, 56, 63, 64, 66, 71];

// Resolve the immutable model schema once at compile time, not for every row.
// Both projections write 141 of the 159 numeric coordinates; the other 18 are
// the inactive query/answer clocks and retain the output's literal zeroes.
const fn projection(query: bool) -> [(u8, u8); 141] {
    const fn contains(values: &[usize], value: usize) -> bool {
        let mut index = 0;
        while index < values.len() {
            if values[index] == value {
                return true;
            }
            index += 1;
        }
        false
    }
    let mut pairs = [(0, 0); 141];
    let (mut source, mut destination, mut count) = (0, 0, 0);
    while source < 84 {
        if !contains(&OMITTED, source) {
            if query || !contains(&SPLIT_CLOCKS, source) {
                pairs[count] = (source as u8, destination as u8);
                count += 1;
            }
            destination += 1;
        }
        source += 1;
    }
    let mut index = 0;
    while index < SPLIT_CLOCKS.len() {
        if !query {
            pairs[count] = (SPLIT_CLOCKS[index] as u8, destination as u8);
            count += 1;
        }
        destination += 1;
        index += 1;
    }
    while source < STORED_WIDTH {
        if source != 84 && source != 88 {
            pairs[count] = (source as u8, destination as u8);
            count += 1;
            destination += 1;
        }
        source += 1;
    }
    assert!(count == pairs.len() && destination == 159);
    pairs
}

const QUERY_PROJECTION: [(u8, u8); 141] = projection(true);
const ANSWER_PROJECTION: [(u8, u8); 141] = projection(false);

pub(crate) fn encode(
    stored: &[f32],
    identity_codes: &[f32; 40],
    day_offset: i64,
    first_day_offset: i64,
    calendar_baselines: &[i64; 7],
) -> Result<[f32; INPUT_WIDTH]> {
    if stored.len() != STORED_WIDTH || stored.iter().any(|v| !v.is_finite()) {
        bail!("V5o requires {STORED_WIDTH} finite stored features");
    }
    let query = match stored[23] {
        0.0 => false,
        1.0 => true,
        _ => bail!("V5o is_query must be binary"),
    };
    for index in [84, 88] {
        if stored[index].fract() != 0.0 || !(0.0..10.0).contains(&stored[index]) {
            bail!("V5o generation rank must be an integer category in [0, 9]");
        }
    }
    if identity_codes
        .iter()
        .any(|x| ![-1.5, -0.5, 0.5, 1.5].contains(x))
    {
        bail!("V5o identity codes must use the four trained categorical values");
    }
    let mut output = [0.0; INPUT_WIDTH];
    let projection = if query {
        &QUERY_PROJECTION
    } else {
        &ANSWER_PROJECTION
    };
    for &(source, destination) in projection {
        output[usize::from(destination)] = bf16::from_f32(stored[usize::from(source)]).to_f32();
    }
    let mut cursor = 159;
    for index in [84, 88] {
        output[cursor + stored[index] as usize] = 1.0;
        cursor += 10;
    }
    output[cursor..cursor + 40].copy_from_slice(identity_codes);
    cursor += 40;
    let calendar_start = if query { cursor } else { cursor + 28 };
    crate::binary_model::calendar::append_relative_day_features(
        &mut output[calendar_start..calendar_start + 28],
        day_offset,
        first_day_offset,
        calendar_baselines,
    )
    .map_err(anyhow::Error::msg)?;
    if output.iter().any(|x| !x.is_finite()) {
        bail!("V5o feature encoding overflowed BF16");
    }
    Ok(output)
}

#[cfg(test)]
mod tests {
    use super::*;

    // Pre-optimization encoder, kept only as an independent readable test control.
    fn reference_encode(
        stored: &[f32],
        identity_codes: &[f32; 40],
        day_offset: i64,
        first_day_offset: i64,
        calendar_baselines: &[i64; 7],
    ) -> Result<[f32; INPUT_WIDTH]> {
        if stored.len() != STORED_WIDTH || stored.iter().any(|v| !v.is_finite()) {
            bail!("V5o requires {STORED_WIDTH} finite stored features");
        }
        let query = match stored[23] {
            0.0 => false,
            1.0 => true,
            _ => bail!("V5o is_query must be binary"),
        };
        for index in [84, 88] {
            if stored[index].fract() != 0.0 || !(0.0..10.0).contains(&stored[index]) {
                bail!("V5o generation rank must be an integer category in [0, 9]");
            }
        }
        if identity_codes
            .iter()
            .any(|x| ![-1.5, -0.5, 0.5, 1.5].contains(x))
        {
            bail!("V5o identity codes must use the four trained categorical values");
        }
        let mut output = [0.0; INPUT_WIDTH];
        let mut cursor = 0;
        for (index, value) in stored.iter().enumerate().take(84) {
            if OMITTED.contains(&index) {
                continue;
            }
            if query || !SPLIT_CLOCKS.contains(&index) {
                output[cursor] = bf16::from_f32(*value).to_f32();
            }
            cursor += 1;
        }
        debug_assert_eq!(cursor, 78);
        for index in SPLIT_CLOCKS {
            if !query {
                output[cursor] = bf16::from_f32(stored[index]).to_f32();
            }
            cursor += 1;
        }
        for (index, value) in stored.iter().enumerate().skip(84) {
            if [84, 88].contains(&index) {
                continue;
            }
            output[cursor] = bf16::from_f32(*value).to_f32();
            cursor += 1;
        }
        debug_assert_eq!(cursor, 159);
        for index in [84, 88] {
            output[cursor + stored[index] as usize] = 1.0;
            cursor += 10;
        }
        output[cursor..cursor + 40].copy_from_slice(identity_codes);
        cursor += 40;
        let calendar_start = if query { cursor } else { cursor + 28 };
        crate::binary_model::calendar::append_relative_day_features(
            &mut output[calendar_start..calendar_start + 28],
            day_offset,
            first_day_offset,
            calendar_baselines,
        )
        .map_err(anyhow::Error::msg)?;
        if output.iter().any(|x| !x.is_finite()) {
            bail!("V5o feature encoding overflowed BF16");
        }
        Ok(output)
    }

    #[test]
    fn direct_projection_preserves_all_feature_bits_and_invalid_input_errors() {
        fn compare(stored: &[f32], codes: &[f32; 40], day: i64, first: i64, baselines: &[i64; 7]) {
            let control = reference_encode(stored, codes, day, first, baselines);
            let direct = encode(stored, codes, day, first, baselines);
            match (control, direct) {
                (Ok(control), Ok(direct)) => {
                    assert_eq!(control.map(f32::to_bits), direct.map(f32::to_bits))
                }
                (Err(control), Err(direct)) => assert_eq!(control.to_string(), direct.to_string()),
                (control, direct) => panic!("projection results differ: {control:?} / {direct:?}"),
            }
        }
        let codes = std::array::from_fn(|i| [-1.5, -0.5, 0.5, 1.5][i % 4]);
        for query in [false, true] {
            let mut stored: [f32; STORED_WIDTH] = std::array::from_fn(|i| (i as f32 - 50.0) / 17.0);
            stored[23] = f32::from(query);
            stored[84] = 0.0;
            stored[88] = 9.0;
            for day in [-36000, 0, 37, 40000, i64::MIN, i64::MAX] {
                compare(&stored, &codes, day, day, &[2, 6, 29, 99, 364, 3649, 36499]);
            }
            for index in 0..STORED_WIDTH {
                for value in [
                    0.0,
                    -0.0,
                    f32::from_bits(1),
                    1.003,
                    f32::MAX,
                    f32::NAN,
                    f32::INFINITY,
                    f32::NEG_INFINITY,
                ] {
                    let mut changed = stored;
                    changed[index] = value;
                    compare(&changed, &codes, 0, 0, &[0; 7]);
                }
            }
            compare(&stored[..148], &codes, 0, 0, &[0; 7]);
            compare(&stored, &[0.0; 40], 0, 0, &[0; 7]);
            compare(&stored, &codes, 0, 0, &[i64::MAX; 7]);
        }
    }

    #[test]
    fn clocks_and_ranks_are_disjoint_and_invalid_inputs_fail() {
        let mut stored = [0.0; STORED_WIDTH];
        stored[84] = 8.0;
        stored[88] = 9.0;
        stored[0] = 2.0;
        stored[22] = 99.0;
        let codes = [-0.5; 40];
        for query in [false, true] {
            stored[23] = f32::from(query);
            let result = encode(&stored, &codes, 0, 0, &[0; 7]).unwrap();
            assert_eq!(result[0], if query { 2.0 } else { 0.0 });
            assert_eq!(result[78], if query { 0.0 } else { 2.0 });
            assert_eq!(result[159..169].iter().sum::<f32>(), 1.0);
            assert_eq!(result[169..179].iter().sum::<f32>(), 1.0);
            assert_eq!(result[167], 1.0);
            assert_eq!(result[178], 1.0);
            let inactive = if query { 247..275 } else { 219..247 };
            assert!(result[inactive].iter().all(|x| *x == 0.0));
        }
        stored[84] = 8.1;
        assert!(encode(&stored, &codes, 0, 0, &[0; 7]).is_err());
        stored[84] = 8.0;
        stored[23] = 0.5;
        assert!(encode(&stored, &codes, 0, 0, &[0; 7]).is_err());
    }
}
