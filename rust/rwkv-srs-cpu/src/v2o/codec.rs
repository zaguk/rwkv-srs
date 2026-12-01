//! Binary codec of the V2o input state for checkpoints.
//!
//! Deterministic little-endian encoding with sorted keys: the same state
//! always produces the same bytes. Derived caches (card statics, the static
//! index) are not stored; they are rebuilt from the decoded state.

use super::HashMap;

use super::catalog::{CardMeta, Catalog, DeckMeta};
use super::encoding::{IdentityTable, ID_DIMS};
use super::features::{CardHistory, DayCount, HistoryState};
use super::state::{CardTracker, V2oState};
use crate::id_encoding::TorchMt19937;

/// Version 2 dropped the per-card stream key and the reset key counter that
/// the removed online reset rule used. Version 3 adds the catalog digest of
/// the history fingerprint. Earlier payloads are refused: their history says
/// nothing about the catalog their rows were committed under.
pub(crate) const STATE_CODEC_VERSION: u32 = 3;
const MAGIC: &[u8; 8] = b"RWV2OST1";

#[derive(Default)]
pub(crate) struct Writer {
    pub(crate) bytes: Vec<u8>,
}

impl Writer {
    fn u8(&mut self, v: u8) {
        self.bytes.push(v);
    }
    fn u32(&mut self, v: u32) {
        self.bytes.extend_from_slice(&v.to_le_bytes());
    }
    fn u64(&mut self, v: u64) {
        self.bytes.extend_from_slice(&v.to_le_bytes());
    }
    fn i64(&mut self, v: i64) {
        self.bytes.extend_from_slice(&v.to_le_bytes());
    }
    fn f64(&mut self, v: f64) {
        self.bytes.extend_from_slice(&v.to_bits().to_le_bytes());
    }
    fn f32(&mut self, v: f32) {
        self.bytes.extend_from_slice(&v.to_bits().to_le_bytes());
    }
    fn bool(&mut self, v: bool) {
        self.u8(u8::from(v));
    }
    fn opt_i64(&mut self, v: Option<i64>) {
        self.bool(v.is_some());
        self.i64(v.unwrap_or(0));
    }
    fn len(&mut self, n: usize) {
        self.u64(n as u64);
    }
    fn sorted<V>(map: &HashMap<i64, V>) -> Vec<(&i64, &V)> {
        let mut entries: Vec<_> = map.iter().collect();
        entries.sort_unstable_by_key(|(k, _)| **k);
        entries
    }
}

pub(crate) struct Reader<'a> {
    bytes: &'a [u8],
    at: usize,
}

impl<'a> Reader<'a> {
    pub(crate) fn new(bytes: &'a [u8]) -> Self {
        Self { bytes, at: 0 }
    }
    fn take(&mut self, n: usize) -> Result<&'a [u8], String> {
        let end = self
            .at
            .checked_add(n)
            .filter(|&end| end <= self.bytes.len())
            .ok_or("V2o state is truncated")?;
        let slice = &self.bytes[self.at..end];
        self.at = end;
        Ok(slice)
    }
    fn u8(&mut self) -> Result<u8, String> {
        Ok(self.take(1)?[0])
    }
    fn u32(&mut self) -> Result<u32, String> {
        Ok(u32::from_le_bytes(
            self.take(4)?.try_into().expect("4 bytes"),
        ))
    }
    fn u64(&mut self) -> Result<u64, String> {
        Ok(u64::from_le_bytes(
            self.take(8)?.try_into().expect("8 bytes"),
        ))
    }
    fn i64(&mut self) -> Result<i64, String> {
        Ok(i64::from_le_bytes(
            self.take(8)?.try_into().expect("8 bytes"),
        ))
    }
    fn f64(&mut self) -> Result<f64, String> {
        let v = f64::from_bits(self.u64()?);
        if !v.is_finite() {
            return Err("V2o state holds a non-finite value".to_string());
        }
        Ok(v)
    }
    fn f32(&mut self) -> Result<f32, String> {
        let v = f32::from_bits(self.u32()?);
        if !v.is_finite() {
            return Err("V2o state holds a non-finite value".to_string());
        }
        Ok(v)
    }
    fn bool(&mut self) -> Result<bool, String> {
        match self.u8()? {
            0 => Ok(false),
            1 => Ok(true),
            _ => Err("V2o state holds an invalid boolean".to_string()),
        }
    }
    fn opt_i64(&mut self) -> Result<Option<i64>, String> {
        let present = self.bool()?;
        let value = self.i64()?;
        if !present && value != 0 {
            return Err("V2o state holds a non-zero absent value".to_string());
        }
        Ok(present.then_some(value))
    }
    fn len(&mut self, element_bytes: usize) -> Result<usize, String> {
        let n = usize::try_from(self.u64()?).map_err(|_| "V2o state length overflows")?;
        let needed = n
            .checked_mul(element_bytes)
            .ok_or("V2o state length overflows")?;
        if needed > self.bytes.len() - self.at {
            return Err("V2o state length exceeds the payload".to_string());
        }
        Ok(n)
    }
    fn finish(&self) -> Result<(), String> {
        if self.at != self.bytes.len() {
            return Err("V2o state has trailing bytes".to_string());
        }
        Ok(())
    }
}

/// Encode the input state and the history fingerprint (rows digest, route
/// digest, count, last ID).
pub(crate) fn encode(
    state: &V2oState,
    digest: &[u8; 32],
    catalog_digest: &[u8; 32],
    count: u64,
    last_review_id: Option<i64>,
) -> Vec<u8> {
    let mut w = Writer::default();
    w.bytes.extend_from_slice(MAGIC);
    w.u32(STATE_CODEC_VERSION);
    // history fingerprint
    w.bytes.extend_from_slice(digest);
    w.bytes.extend_from_slice(catalog_digest);
    w.u64(count);
    w.opt_i64(last_review_id);
    // scalars
    let h = &state.history;
    w.i64(h.anchor);
    w.opt_i64(h.origin_day);
    w.opt_i64(h.last_finish);
    w.u64(h.index);
    w.u64(h.firsts);
    w.opt_i64(state.user_first_ms);
    w.u64(state.next_note_label as u64);
    w.u64(state.next_deck_label as u64);
    // catalog
    let cards = Writer::sorted(&state.catalog.cards);
    w.len(cards.len());
    for (id, c) in cards {
        w.i64(*id);
        w.i64(c.note);
        w.i64(c.deck);
        w.i64(c.note_ms);
        w.bool(c.reconstructed);
    }
    let decks = Writer::sorted(&state.catalog.decks);
    w.len(decks.len());
    for (id, d) in decks {
        w.i64(*id);
        w.i64(d.preset);
        w.i64(d.deck_ms);
        w.i64(d.preset_ms);
        w.bool(d.reconstructed);
    }
    // trackers
    let trackers = Writer::sorted(&state.trackers);
    w.len(trackers.len());
    for (id, t) in trackers {
        w.i64(*id);
        w.i64(t.first_export);
        w.opt_i64(t.last_rated_kind);
        w.bool(t.rated_rows);
        w.bool(t.active);
        w.bool(t.was_reset);
        w.bool(t.cram_pending);
    }
    // history maps
    let days = Writer::sorted(&h.day_counts);
    w.len(days.len());
    for (day, c) in days {
        w.i64(*day);
        w.u64(c.reviews);
        w.u64(c.firsts);
    }
    let card_history = Writer::sorted(&h.cards);
    w.len(card_history.len());
    for (id, c) in card_history {
        w.i64(*id);
        w.i64(c.last_finish);
        w.u64(c.last_index);
        w.u64(c.firsts_at_last);
        w.i64(c.first_finish);
        w.i64(c.first_query_day);
        w.i64(c.first_answer_day);
        w.i64(c.first_start);
        w.f64(c.last_pass_seconds);
        w.f64(c.longest_pass_seconds);
        w.len(c.study_days.len());
        for d in &c.study_days {
            w.i64(*d);
        }
    }
    for map in [&h.note_last, &h.deck_last, &h.preset_last] {
        let entries = Writer::sorted(map);
        w.len(entries.len());
        for (k, v) in entries {
            w.i64(*k);
            w.i64(*v);
        }
    }
    // identity
    let identity = &state.identity;
    w.bool(identity.baselines.is_some());
    for b in identity.baselines.unwrap_or([0; 7]) {
        w.i64(b);
    }
    let rng = identity.rng.to_torch_rng_state_bytes();
    w.len(rng.len());
    w.bytes.extend_from_slice(&rng);
    for (stream, vectors) in identity.vectors.iter().enumerate() {
        let entries = Writer::sorted(vectors);
        w.len(entries.len());
        for (k, v) in entries {
            debug_assert_eq!(v.len(), ID_DIMS[stream]);
            w.i64(*k);
            for x in v {
                w.f32(*x);
            }
        }
    }
    w.bytes
}

/// The decoded state plus the history fingerprint (rows digest, route
/// digest, count, last ID).
pub(crate) type Decoded = (V2oState, [u8; 32], [u8; 32], u64, Option<i64>);

pub(crate) fn decode(bytes: &[u8], seed: u64) -> Result<Decoded, String> {
    let mut r = Reader::new(bytes);
    if r.take(8)? != MAGIC {
        return Err("not a V2o state payload".to_string());
    }
    let version = r.u32()?;
    if version != STATE_CODEC_VERSION {
        return Err(format!(
            "This V2o checkpoint holds state format {version}; this build reads only format {STATE_CODEC_VERSION}. Build it again with rebuild_collection."
        ));
    }
    let digest: [u8; 32] = r.take(32)?.try_into().expect("32 bytes");
    let catalog_digest: [u8; 32] = r.take(32)?.try_into().expect("32 bytes");
    let count = r.u64()?;
    let last_review_id = r.opt_i64()?;
    if (count == 0) != last_review_id.is_none()
        || (count == 0 && (digest != [0; 32] || catalog_digest != [0; 32]))
    {
        return Err("V2o empty history metadata is inconsistent".to_string());
    }
    let anchor = r.i64()?;
    let mut state = V2oState::empty(anchor, seed);
    let h = &mut state.history;
    h.origin_day = r.opt_i64()?;
    h.last_finish = r.opt_i64()?;
    h.index = r.u64()?;
    h.firsts = r.u64()?;
    state.user_first_ms = r.opt_i64()?;
    state.next_note_label = usize::try_from(r.u64()?).map_err(|_| "label overflows")?;
    state.next_deck_label = usize::try_from(r.u64()?).map_err(|_| "label overflows")?;
    let mut catalog = Catalog::default();
    for _ in 0..r.len(33)? {
        let id = r.i64()?;
        let card = CardMeta {
            note: r.i64()?,
            deck: r.i64()?,
            note_ms: r.i64()?,
            reconstructed: r.bool()?,
        };
        if catalog.cards.insert(id, card).is_some() {
            return Err("V2o state repeats a card".to_string());
        }
    }
    for _ in 0..r.len(33)? {
        let id = r.i64()?;
        let deck = DeckMeta {
            preset: r.i64()?,
            deck_ms: r.i64()?,
            preset_ms: r.i64()?,
            reconstructed: r.bool()?,
        };
        if catalog.decks.insert(id, deck).is_some() {
            return Err("V2o state repeats a deck".to_string());
        }
    }
    state.catalog = catalog;
    for _ in 0..r.len(29)? {
        let id = r.i64()?;
        let tracker = CardTracker {
            first_export: r.i64()?,
            last_rated_kind: r.opt_i64()?,
            rated_rows: r.bool()?,
            active: r.bool()?,
            was_reset: r.bool()?,
            cram_pending: r.bool()?,
        };
        if state.trackers.insert(id, tracker).is_some() {
            return Err("V2o state repeats a card tracker".to_string());
        }
    }
    let h: &mut HistoryState = &mut state.history;
    for _ in 0..r.len(24)? {
        let day = r.i64()?;
        let count = DayCount {
            reviews: r.u64()?,
            firsts: r.u64()?,
        };
        h.day_counts.insert(day, count);
    }
    for _ in 0..r.len(80)? {
        let id = r.i64()?;
        let mut card = CardHistory {
            last_finish: r.i64()?,
            last_index: r.u64()?,
            firsts_at_last: r.u64()?,
            first_finish: r.i64()?,
            first_query_day: r.i64()?,
            first_answer_day: r.i64()?,
            first_start: r.i64()?,
            last_pass_seconds: r.f64()?,
            longest_pass_seconds: r.f64()?,
            study_days: Vec::new(),
        };
        let n = r.len(8)?;
        card.study_days.reserve(n);
        for _ in 0..n {
            card.study_days.push(r.i64()?);
        }
        if !card.study_days.windows(2).all(|w| w[0] < w[1]) {
            return Err("V2o study days must be strictly increasing".to_string());
        }
        h.cards.insert(id, card);
    }
    for map in [&mut h.note_last, &mut h.deck_last, &mut h.preset_last] {
        for _ in 0..r.len(16)? {
            let k = r.i64()?;
            let v = r.i64()?;
            map.insert(k, v);
        }
    }
    let has_baselines = r.bool()?;
    let mut baselines = [0i64; 7];
    for b in baselines.iter_mut() {
        *b = r.i64()?;
    }
    let rng_len = r.len(1)?;
    let rng = TorchMt19937::from_torch_rng_state(r.take(rng_len)?)?;
    let mut identity = IdentityTable::seeded(seed);
    identity.rng = rng;
    identity.baselines = has_baselines.then_some(baselines);
    for (stream, dims) in ID_DIMS.iter().enumerate() {
        for _ in 0..r.len(8 + 4 * dims)? {
            let k = r.i64()?;
            let mut v = Vec::with_capacity(*dims);
            for _ in 0..*dims {
                let x = r.f32()?;
                if ![-1.5, -0.5, 0.5, 1.5].contains(&x) {
                    return Err("V2o identity value outside {-1.5, -0.5, 0.5, 1.5}".to_string());
                }
                v.push(x);
            }
            identity.vectors[stream].insert(k, v);
        }
    }
    state.identity = identity;
    r.finish()?;
    Ok((state, digest, catalog_digest, count, last_review_id))
}
