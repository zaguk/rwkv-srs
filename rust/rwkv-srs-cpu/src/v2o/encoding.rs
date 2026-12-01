//! Rounding, projection (52 -> 70) and encoding (70 -> 166): contract part 3
//! sections 0-2 with the v2.l/m/n summaries appended to the projection.

use super::HashMap;

use crate::id_encoding::TorchMt19937;

use super::features::StoredRow;
use super::{ENCODED_WIDTH, PROJECTED_WIDTH, STORED_WIDTH};

pub(crate) const PERIODS: [i64; 7] = [3, 7, 30, 100, 365, 3650, 36500];
/// Identity vector widths in encoding order: card, note, deck, preset.
pub(crate) const ID_DIMS: [usize; 4] = [12, 12, 8, 8];
pub(crate) const ID_OFFSET: usize = PROJECTED_WIDTH;
pub(crate) const QUERY_CALENDAR_OFFSET: usize = PROJECTED_WIDTH + 40;
pub(crate) const ANSWER_CALENDAR_OFFSET: usize = QUERY_CALENDAR_OFFSET + 28;

const SPLIT_INDICES: [usize; 18] = [
    0, 1, 2, 3, 4, 5, 6, 7, 16, 17, 20, 21, 36, 37, 38, 39, 40, 41,
];
const QUERY_ONLY: std::ops::Range<usize> = 24..30;
const ANSWER_ONLY: std::ops::Range<usize> = 30..36;

pub(crate) type StoredBf16 = [f32; STORED_WIDTH];

/// float32 -> bfloat16, round to nearest, ties to even (finite inputs).
#[inline]
pub(crate) fn bf16_from_f32(x: f32) -> f32 {
    let bits = u64::from(x.to_bits());
    let rounded = ((bits + 0x7FFF + ((bits >> 16) & 1)) >> 16) << 16;
    f32::from_bits(rounded as u32)
}

/// float64 -> float32 (RNE) -> bfloat16 (RNE): `torch.tensor(x, dtype=torch.bfloat16)`.
#[inline]
pub(crate) fn bf16_from_f64(x: f64) -> f32 {
    bf16_from_f32(x as f32)
}

pub(crate) fn round_stored(row: &StoredRow) -> StoredBf16 {
    let mut out = [0.0f32; STORED_WIDTH];
    for (o, &v) in out.iter_mut().zip(row) {
        *o = bf16_from_f64(v);
    }
    out
}

/// 52 stored values -> 70 projected values.
pub(crate) fn project(stored: &StoredBf16, out: &mut [f32]) -> Result<(), String> {
    debug_assert_eq!(out.len(), PROJECTED_WIDTH);
    let q = stored[23];
    let is_query = match q {
        x if x == 1.0 => true,
        x if x == 0.0 => false,
        _ => return Err("stored is_query must be 0 or 1".to_string()),
    };
    let mut base = [0.0f32; 42];
    base.copy_from_slice(&stored[..42]);
    base[22] = 0.0;
    if is_query && [8, 9, 10, 11, 12, 22].iter().any(|&c| base[c] != 0.0) {
        return Err("query rows must carry no answer columns".to_string());
    }
    let mut copies = [0.0f32; 18];
    if !is_query {
        for (c, &i) in copies.iter_mut().zip(SPLIT_INDICES.iter()) {
            *c = base[i];
        }
        for i in QUERY_ONLY {
            base[i] = 0.0;
        }
        for &i in &SPLIT_INDICES {
            base[i] = 0.0;
        }
    } else {
        for i in ANSWER_ONLY {
            base[i] = 0.0;
        }
    }
    out[..42].copy_from_slice(&base);
    out[42..60].copy_from_slice(&copies);
    out[60..67].copy_from_slice(&stored[42..49]);
    out[67..70].copy_from_slice(&stored[49..52]);
    Ok(())
}

/// The 4 calendar values of one period: sin/cos of the day and of the first
/// day, angle `float32(2 pi / p) * float32(k)` in float32, sin/cos rounded to
/// float32 and then to bf16.
fn period_values(day: i64, first: i64, period: i64, baseline: i64, out: &mut [f32]) {
    let step = (2.0 * std::f64::consts::PI / period as f64) as f32;
    for (offset, value) in [day, first].into_iter().enumerate() {
        let k = (baseline + value).rem_euclid(period);
        let theta = f64::from(step * k as f32);
        out[2 * offset] = bf16_from_f32(theta.sin() as f32);
        out[2 * offset + 1] = bf16_from_f32(theta.cos() as f32);
    }
}

/// `period_values` for every phase of every period, computed once with the
/// same arithmetic: (sin, cos) of phase k.
fn period_tables() -> &'static [Vec<[f32; 2]>; 7] {
    static TABLES: std::sync::OnceLock<[Vec<[f32; 2]>; 7]> = std::sync::OnceLock::new();
    TABLES.get_or_init(|| {
        std::array::from_fn(|index| {
            let period = PERIODS[index];
            (0..period)
                .map(|k| {
                    let mut out = [0.0f32; 4];
                    period_values(k, 0, period, 0, &mut out);
                    [out[0], out[1]]
                })
                .collect()
        })
    })
}

pub(crate) fn calendar(days: (i64, i64), baselines: &[i64; 7], out: &mut [f32]) {
    debug_assert_eq!(out.len(), 28);
    let tables = period_tables();
    for (index, (&period, &baseline)) in PERIODS.iter().zip(baselines).enumerate() {
        let table = &tables[index];
        for (offset, value) in [days.0, days.1].into_iter().enumerate() {
            let [sin, cos] = table[(baseline + value).rem_euclid(period) as usize];
            out[4 * index + 2 * offset] = sin;
            out[4 * index + 2 * offset + 1] = cos;
        }
    }
}

/// Identity vectors per (stream, entity key) and the calendar baselines.
///
/// A runtime draws them from its persisted seed: the 7 baselines first (when
/// the first row is encoded), then each entity's vector on first appearance,
/// card before note before deck before preset. Qualification may instead
/// supply a frozen table (the reference's seed-1234 draws).
#[derive(Clone, Debug)]
pub(crate) struct IdentityTable {
    pub(crate) vectors: [HashMap<i64, Vec<f32>>; 4],
    pub(crate) baselines: Option<[i64; 7]>,
    pub(crate) rng: TorchMt19937,
    pub(crate) frozen: bool,
}

impl IdentityTable {
    pub(crate) fn seeded(seed: u64) -> Self {
        Self {
            vectors: Default::default(),
            baselines: None,
            rng: TorchMt19937::seed_from_u64(seed),
            frozen: false,
        }
    }

    pub(crate) fn frozen(vectors: [HashMap<i64, Vec<f32>>; 4], baselines: [i64; 7]) -> Self {
        Self {
            vectors,
            baselines: Some(baselines),
            rng: TorchMt19937::seed_from_u64(0),
            frozen: true,
        }
    }

    pub(crate) fn baselines(&mut self) -> Result<[i64; 7], String> {
        if let Some(b) = self.baselines {
            return Ok(b);
        }
        if self.frozen {
            return Err("frozen identity table has no calendar baselines".to_string());
        }
        let mut b = [0i64; 7];
        for (slot, &period) in b.iter_mut().zip(PERIODS.iter()) {
            *slot = i64::from(self.rng.random_u32() % period as u32);
        }
        self.baselines = Some(b);
        Ok(b)
    }

    /// Ensure vectors exist for one row's (card, note, deck, preset) keys.
    pub(crate) fn ensure(&mut self, keys: [i64; 4]) -> Result<(), String> {
        for (stream, key) in keys.into_iter().enumerate() {
            if self.vectors[stream].contains_key(&key) {
                continue;
            }
            if self.frozen {
                return Err(format!(
                    "frozen identity table has no vector for stream {stream} key {key}"
                ));
            }
            let vector = self.rng.id_encoding(ID_DIMS[stream]);
            self.vectors[stream].insert(key, vector);
        }
        Ok(())
    }

    /// Write the 40 identity values (vectors must already exist).
    pub(crate) fn write(&self, keys: [i64; 4], out: &mut [f32]) {
        let mut offset = 0;
        for (stream, key) in keys.into_iter().enumerate() {
            let vector = &self.vectors[stream][&key];
            out[offset..offset + ID_DIMS[stream]].copy_from_slice(vector);
            offset += ID_DIMS[stream];
        }
    }
}

/// One encoded row: projected values, identity values and the calendar of
/// the row's own clock (the other calendar block stays 0).
pub(crate) fn encode_row(
    stored: &StoredBf16,
    is_query: bool,
    keys: [i64; 4],
    days: (i64, i64),
    identity: &IdentityTable,
    baselines: &[i64; 7],
    out: &mut [f32],
) -> Result<(), String> {
    debug_assert_eq!(out.len(), ENCODED_WIDTH);
    out.fill(0.0);
    project(stored, &mut out[..PROJECTED_WIDTH])?;
    identity.write(keys, &mut out[ID_OFFSET..ID_OFFSET + 40]);
    let offset = if is_query {
        QUERY_CALENDAR_OFFSET
    } else {
        ANSWER_CALENDAR_OFFSET
    };
    calendar(days, baselines, &mut out[offset..offset + 28]);
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn calendar_table_matches_direct_computation() {
        let baselines = [1, 5, 17, 99, 300, 3_000, 36_000];
        for day in [
            -40_000i64, -1, 0, 1, 2, 364, 365, 3_649, 36_499, 36_500, 123_456,
        ] {
            for first in [0i64, 7, -3, 40_000] {
                let mut fast = [0.0f32; 28];
                calendar((day, first), &baselines, &mut fast);
                let mut direct = [0.0f32; 28];
                for (index, (&period, &baseline)) in PERIODS.iter().zip(&baselines).enumerate() {
                    period_values(
                        day,
                        first,
                        period,
                        baseline,
                        &mut direct[4 * index..4 * index + 4],
                    );
                }
                assert_eq!(fast.map(f32::to_bits), direct.map(f32::to_bits));
            }
        }
        for (index, &period) in PERIODS.iter().enumerate() {
            for k in 0..period {
                let mut direct = [0.0f32; 4];
                period_values(k, 0, period, 0, &mut direct);
                assert_eq!(
                    period_tables()[index][k as usize].map(f32::to_bits),
                    [direct[0].to_bits(), direct[1].to_bits()]
                );
            }
        }
    }

    #[test]
    fn bf16_rounds_through_float32_like_torch() {
        // The contract's example: float64 -1.1132813032 rounds to -1.109375 via
        // float32 (and to -1.1171875 by a direct float64 rounding).
        assert_eq!(bf16_from_f64(-1.1132813032), -1.109375);
        assert_eq!(bf16_from_f64(0.693147), 0.69140625);
        assert_eq!(bf16_from_f64(3.153718), 3.15625);
        for v in [0.0, 1.0, -1.0, -2.0, 1.5] {
            assert_eq!(bf16_from_f64(v), v as f32);
        }
    }
}
