//! V2o (`v2-xabdfhijklmn-w1-9000`) input front end.
//!
//! The model is V1's network with a 166-wide first layer and no curve heads;
//! this module turns raw Anki collection data into its rows. Raw revlog rows,
//! the cards table and the decks table go in; per-review query and answer rows
//! (52 stored bf16 values, projected to 70 and encoded to 166) and recurrent
//! entity keys come out. The specification is the reference bundle's input
//! contract, as implemented bit for bit by `tests/v2o/reference.py`.
//!
//! Everything works on raw Anki IDs. Reconstructed notes, decks and presets
//! of deleted cards use keys in a reserved negative namespace.

pub(crate) mod catalog;
pub(crate) mod codec;
pub(crate) mod encoding;
pub(crate) mod features;
pub(crate) mod pack;
pub(crate) mod qualification;
pub(crate) mod raw;
pub(crate) mod reconstruction;
pub(crate) mod state;
#[cfg(test)]
mod undo_tests;

/// V2o's internal maps are keyed by integers and never iterated in an
/// order that reaches outputs (serialization and ordering sort first), so
/// they use a fast deterministic multiply-rotate hasher instead of SipHash.
pub(crate) type HashMap<K, V> = std::collections::HashMap<K, V, FastHash>;
pub(crate) type HashSet<K> = std::collections::HashSet<K, FastHash>;
pub(crate) type FastHash = std::hash::BuildHasherDefault<FxHasher>;

#[derive(Default, Clone, Copy)]
pub(crate) struct FxHasher {
    hash: u64,
}

impl FxHasher {
    #[inline]
    fn add(&mut self, word: u64) {
        self.hash = (self.hash.rotate_left(5) ^ word).wrapping_mul(0x51_7c_c1_b7_27_22_0a_95);
    }
}

impl std::hash::Hasher for FxHasher {
    #[inline]
    fn write(&mut self, bytes: &[u8]) {
        let mut chunks = bytes.chunks_exact(8);
        for chunk in &mut chunks {
            self.add(u64::from_le_bytes(chunk.try_into().expect("8-byte chunk")));
        }
        for &byte in chunks.remainder() {
            self.add(u64::from(byte));
        }
    }
    #[inline]
    fn write_u8(&mut self, i: u8) {
        self.add(u64::from(i));
    }
    #[inline]
    fn write_u32(&mut self, i: u32) {
        self.add(u64::from(i));
    }
    #[inline]
    fn write_u64(&mut self, i: u64) {
        self.add(i);
    }
    #[inline]
    fn write_i64(&mut self, i: i64) {
        self.add(i as u64);
    }
    #[inline]
    fn write_usize(&mut self, i: usize) {
        self.add(i as u64);
    }
    #[inline]
    fn finish(&self) -> u64 {
        // Hash tables index buckets by the low bits; after the multiply those
        // depend only on the key's low bits (regular for millisecond IDs), so
        // rotate the well-mixed high bits down, as rustc-hash 2 does.
        self.hash.rotate_left(26)
    }
}

pub(crate) const STORED_WIDTH: usize = 52;
pub(crate) const PROJECTED_WIDTH: usize = 70;
pub(crate) const ENCODED_WIDTH: usize = 166;
pub(crate) const DAY_MS: i64 = 86_400_000;

/// Base of the reserved key namespace for reconstructed notes, decks and the
/// preset created for a user without one: `SYNTHETIC_BASE + label`.
pub(crate) const SYNTHETIC_BASE: i64 = -(1_i64 << 61);
/// Shared "unknown preset" scope/route key (a card whose home deck has no
/// decks row). Legacy research behaviour; it cannot occur in a live
/// collection but the contract defines it.
pub(crate) const UNKNOWN_KEY: i64 = -(1_i64 << 62);

pub(crate) const MODEL_FORMAT: &str = "srs_rwkv_v2_xabdfhijklmn_four_rating_v1";
pub(crate) const INPUT_SCHEMA: &str = "v2_xabdfhijklmn_card_summaries_166_v1";
pub(crate) const FEATURE_STATE_SCHEMA: &str = "v2o_raw_collection_feature_state_v1";
pub(crate) const OUTPUT_SCHEMA: &str = "v2o_immediate_four_rating_pass_probability_v1";
pub(crate) const SCHEMA_MARKER: &str = "_v2_xabdfhijklmn_card_summaries_166_v1";
