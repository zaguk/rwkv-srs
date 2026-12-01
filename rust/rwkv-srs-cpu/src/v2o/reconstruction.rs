//! Change v2.h: deleted cards get reconstructed notes, decks and presets.
//!
//! A port of the bundle's `rwkv/deleted_card_reconstruction.py` (`reconstruct`,
//! scope "deleted", default `Config`) to raw IDs. Only raw card IDs, first
//! export reviews, the surviving cards' decks and presets, deck and preset
//! creation times (their raw IDs) and the user's earliest export review enter.

use std::collections::BTreeMap;

use super::HashMap;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct ReconstructionConfig {
    pub(crate) creation_run_ms: i64,
    pub(crate) adjacent_runs: i64,
    pub(crate) min_deck_cards: usize,
    pub(crate) note_chain_ms: i64,
    pub(crate) note_max_cards: usize,
    pub(crate) note_isolation_ms: i64,
    pub(crate) borrow_ms: i64,
}

impl Default for ReconstructionConfig {
    fn default() -> Self {
        Self {
            creation_run_ms: 600_000,
            adjacent_runs: 3,
            min_deck_cards: 5,
            note_chain_ms: 2,
            note_max_cards: 6,
            note_isolation_ms: 1_000,
            borrow_ms: 60_000,
        }
    }
}

pub(crate) const DEFAULT_PRESET_CREATION_MS: i64 = 1;

/// Deck assignment of one deleted card.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum ReconstructedDeck {
    /// The raw deck ID of a present deck (step 2, borrowing).
    Borrowed(i64),
    /// The label of a synthetic deck (step 3).
    Synthetic(usize),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct ReconstructedCard {
    pub(crate) cid: i64,
    pub(crate) note_label: usize,
    pub(crate) note_ms: i64,
    pub(crate) deck: ReconstructedDeck,
}

/// A synthetic deck: its preset (`None` = the new preset of a user without
/// any) and creation-time estimate.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct SyntheticDeck {
    pub(crate) preset: Option<i64>,
    pub(crate) preset_ms: i64,
    pub(crate) deck_ms: i64,
}

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub(crate) struct Reconstruction {
    /// Deleted cards in ascending raw ID order.
    pub(crate) cards: Vec<ReconstructedCard>,
    pub(crate) decks: Vec<SyntheticDeck>,
    pub(crate) notes: usize,
    pub(crate) borrowed: usize,
}

/// Inputs gathered from one snapshot.
pub(crate) struct ReconstructionInputs<'a> {
    /// Deleted cards (retained reviews, no cards row): raw IDs ascending.
    pub(crate) deleted: &'a [i64],
    /// t(X) of each deleted card, aligned.
    pub(crate) deleted_first_ms: &'a [i64],
    /// Every other known card's raw ID (present cards, including never
    /// reviewed ones, and export cids without retained reviews).
    pub(crate) other_raw_ids: &'a [i64],
    /// Present cards: (raw ID, home deck raw ID).
    pub(crate) present_cards: &'a [(i64, i64)],
    /// Decks: raw ID -> preset raw ID.
    pub(crate) deck_presets: &'a BTreeMap<i64, i64>,
    pub(crate) user_first_ms: i64,
}

fn find(parent: &mut [usize], mut x: usize) -> usize {
    let mut root = x;
    while parent[root] != root {
        root = parent[root];
    }
    while parent[x] != root {
        let next = parent[x];
        parent[x] = root;
        x = next;
    }
    root
}

/// Connected components; labels are each component's smallest node.
fn components(n: usize, edges: &[(usize, usize)]) -> Vec<usize> {
    let mut parent: Vec<usize> = (0..n).collect();
    for &(x, y) in edges {
        let (rx, ry) = (find(&mut parent, x), find(&mut parent, y));
        if rx != ry {
            let (low, high) = if rx < ry { (rx, ry) } else { (ry, rx) };
            parent[high] = low;
        }
    }
    (0..n).map(|x| find(&mut parent, x)).collect()
}

/// Dense labels (0..k) in ascending order of the given values.
fn dense_labels(values: &[i64]) -> Vec<usize> {
    let mut sorted = values.to_vec();
    sorted.sort_unstable();
    sorted.dedup();
    values
        .iter()
        .map(|v| sorted.binary_search(v).expect("value present"))
        .collect()
}

/// Step 1: note label per deleted card and each note's creation time.
pub(crate) fn notes(
    raw_ids: &[i64],
    other_raw_ids: &[i64],
    config: &ReconstructionConfig,
) -> (Vec<usize>, Vec<i64>) {
    let n = raw_ids.len();
    let mut order: Vec<usize> = (0..n).collect();
    order.sort_by_key(|&i| (raw_ids[i], i));
    let r: Vec<i64> = order.iter().map(|&i| raw_ids[i]).collect();
    let mut label_sorted: Vec<i64> = (0..n as i64).collect();
    if n >= 2 {
        let mut group = vec![0usize; n];
        let mut starts = vec![true; n];
        for i in 1..n {
            starts[i] = r[i] - r[i - 1] > config.note_chain_ms;
            group[i] = group[i - 1] + usize::from(starts[i]);
        }
        let groups = group[n - 1] + 1;
        let mut size = vec![0usize; groups];
        let mut lo = vec![0i64; groups];
        let mut hi = vec![0i64; groups];
        for i in 0..n {
            if size[group[i]] == 0 {
                lo[group[i]] = r[i];
            }
            size[group[i]] += 1;
            hi[group[i]] = r[i];
        }
        let far = i64::MAX / 2;
        let mut others = other_raw_ids.to_vec();
        others.sort_unstable();
        let mut good = vec![false; groups];
        for g in 0..groups {
            let before = if g > 0 {
                lo[g] - hi[g - 1]
            } else {
                lo[g] - (-far)
            };
            let after = if g + 1 < groups {
                lo[g + 1] - hi[g]
            } else {
                far - hi[g]
            };
            let mut isolation = before.min(after);
            if !others.is_empty() {
                let p = others.partition_point(|&x| x < lo[g]);
                let below = if p > 0 { lo[g] - others[p - 1] } else { far };
                let q = others.partition_point(|&x| x <= hi[g]);
                let above = if q < others.len() {
                    others[q] - hi[g]
                } else {
                    far
                };
                isolation = isolation.min(below.min(above));
            }
            good[g] = size[g] >= 2
                && size[g] <= config.note_max_cards
                && isolation >= config.note_isolation_ms;
        }
        for i in 0..n {
            if good[group[i]] {
                label_sorted[i] = n as i64 + group[i] as i64;
            }
        }
    }
    let mut label_raw = vec![0i64; n];
    for (sorted_position, &original) in order.iter().enumerate() {
        label_raw[original] = label_sorted[sorted_position];
    }
    let label = dense_labels(&label_raw);
    let count = label.iter().copied().max().map_or(0, |m| m + 1);
    let mut created = vec![i64::MAX; count];
    for (i, &l) in label.iter().enumerate() {
        created[l] = created[l].min(raw_ids[i]);
    }
    (label, created)
}

/// Step 3: deck label per (non-borrowing) deleted card.
pub(crate) fn decks(
    raw_ids: &[i64],
    first_ms: &[i64],
    config: &ReconstructionConfig,
) -> Vec<usize> {
    let n = raw_ids.len();
    if n == 0 {
        return Vec::new();
    }
    let mut by_id: Vec<usize> = (0..n).collect();
    by_id.sort_by_key(|&i| (raw_ids[i], i));
    let valid: Vec<bool> = by_id.iter().map(|&i| raw_ids[i] <= first_ms[i]).collect();
    let mut run = vec![0i64; n];
    let mut current = 0i64;
    for position in 0..n {
        if position > 0 {
            let new_run = raw_ids[by_id[position]] - raw_ids[by_id[position - 1]]
                > config.creation_run_ms
                || !valid[position]
                || !valid[position - 1];
            if new_run {
                current += 1;
            }
        }
        run[by_id[position]] = current;
    }
    let n_runs = (current + 1) as usize;
    let mut by_first: Vec<usize> = (0..n).collect();
    by_first.sort_by_key(|&i| (first_ms[i], raw_ids[i], i));
    let mut edges: Vec<(usize, usize)> = (0..n).map(|i| (i, n + run[i] as usize)).collect();
    for pair in by_first.windows(2) {
        let (a, b) = (pair[0], pair[1]);
        if (run[a] - run[b]).abs() <= config.adjacent_runs {
            edges.push((a, b));
        }
    }
    let roots: Vec<i64> = components(n + n_runs, &edges)[..n]
        .iter()
        .map(|&x| x as i64)
        .collect();
    let mut label = dense_labels(&roots);
    let mut size = vec![0usize; label.iter().copied().max().unwrap_or(0) + 1];
    for &l in &label {
        size[l] += 1;
    }
    let big: Vec<bool> = label
        .iter()
        .map(|&l| size[l] >= config.min_deck_cards)
        .collect();
    if big.iter().any(|&b| b) && !big.iter().all(|&b| b) {
        let f: Vec<i64> = by_first.iter().map(|&i| first_ms[i]).collect();
        let big_pos: Vec<usize> = (0..n).filter(|&p| big[by_first[p]]).collect();
        let small_pos: Vec<usize> = (0..n).filter(|&p| !big[by_first[p]]).collect();
        let mut new_label = label.clone();
        for &s in &small_pos {
            let j = big_pos.partition_point(|&b| b < s);
            let left = big_pos[j.saturating_sub(1)];
            let right = big_pos[j.min(big_pos.len() - 1)];
            let d_left = if j > 0 { f[s] - f[left] } else { i64::MAX };
            let d_right = if j < big_pos.len() {
                f[right] - f[s]
            } else {
                i64::MAX
            };
            let target = if d_left <= d_right { left } else { right };
            new_label[by_first[s]] = label[by_first[target]];
        }
        let as_i64: Vec<i64> = new_label.iter().map(|&x| x as i64).collect();
        label = dense_labels(&as_i64);
    }
    label
}

/// Step 5: a synthetic deck's creation-time estimate.
pub(crate) fn deck_creation_ms(raw_ids: &[i64], first_ms: &[i64], user_first_ms: i64) -> i64 {
    let ok: Vec<usize> = (0..raw_ids.len())
        .filter(|&i| raw_ids[i] <= first_ms[i])
        .collect();
    let indices: Vec<usize> = if ok.is_empty() {
        (0..raw_ids.len()).collect()
    } else {
        ok
    };
    let r: Vec<i64> = indices.iter().map(|&i| raw_ids[i]).collect();
    let f: Vec<i64> = indices.iter().map(|&i| first_ms[i]).collect();
    let before = r.iter().filter(|&&x| x < user_first_ms).count();
    // np.mean(r < user_first) >= 0.5, compared exactly as a fraction.
    if 2 * before >= r.len() {
        f.iter().copied().min().expect("deck has members") - 1
    } else {
        r.iter().copied().min().expect("deck has members") - 1
    }
}

/// Step 4: the preset for one synthetic deck (raw preset IDs ascending; ties
/// go to the smaller ID).
pub(crate) fn deck_preset(deck_first_ms: i64, presets: &[i64], counts: &[u64]) -> Option<i64> {
    if presets.is_empty() {
        return None;
    }
    let argmax = |indices: &[usize]| -> usize {
        let mut best = indices[0];
        for &i in indices {
            if counts[i] > counts[best] {
                best = i;
            }
        }
        best
    };
    let ok: Vec<usize> = (0..presets.len())
        .filter(|&i| presets[i] <= deck_first_ms)
        .collect();
    if !ok.is_empty() && ok.iter().map(|&i| counts[i]).sum::<u64>() > 0 {
        return Some(presets[argmax(&ok)]);
    }
    let all: Vec<usize> = (0..presets.len()).collect();
    if counts.iter().sum::<u64>() > 0 {
        Some(presets[argmax(&all)])
    } else {
        Some(presets[0])
    }
}

pub(crate) fn reconstruct(
    inputs: &ReconstructionInputs<'_>,
    config: &ReconstructionConfig,
) -> Reconstruction {
    let deleted = inputs.deleted;
    let first = inputs.deleted_first_ms;
    debug_assert!(deleted.windows(2).all(|w| w[0] < w[1]));
    let (note_label, note_ms) = notes(deleted, inputs.other_raw_ids, config);

    // Step 2: borrowing from the nearest present card (lower ID on a tie).
    let mut anchors: Vec<(i64, i64)> = inputs
        .present_cards
        .iter()
        .copied()
        .filter(|(_, deck)| inputs.deck_presets.contains_key(deck))
        .collect();
    anchors.sort_by_key(|&(id, _)| id);
    let mut borrowed: Vec<Option<i64>> = vec![None; deleted.len()];
    if config.borrow_ms > 0 && !anchors.is_empty() {
        for (i, &raw) in deleted.iter().enumerate() {
            let p = anchors.partition_point(|&(id, _)| id < raw);
            let d_left = if p > 0 {
                raw - anchors[p - 1].0
            } else {
                i64::MAX
            };
            let d_right = if p < anchors.len() {
                anchors[p].0 - raw
            } else {
                i64::MAX
            };
            let j = if d_left <= d_right {
                p.saturating_sub(1)
            } else {
                p
            }
            .min(anchors.len() - 1);
            let near = d_left.min(d_right) <= config.borrow_ms;
            let deck = anchors[j].1;
            // A present deck's creation time is its raw ID.
            if near && deck <= first[i] {
                borrowed[i] = Some(deck);
            }
        }
    }
    let rest: Vec<usize> = (0..deleted.len())
        .filter(|&i| borrowed[i].is_none())
        .collect();
    let rest_raw: Vec<i64> = rest.iter().map(|&i| deleted[i]).collect();
    let rest_first: Vec<i64> = rest.iter().map(|&i| first[i]).collect();
    let rest_label = decks(&rest_raw, &rest_first, config);

    // Step 4: presets by present-card counts.
    let mut presets: Vec<i64> = inputs.deck_presets.values().copied().collect();
    presets.sort_unstable();
    presets.dedup();
    let mut held: HashMap<i64, u64> = HashMap::default();
    for (_, deck) in inputs.present_cards {
        if let Some(preset) = inputs.deck_presets.get(deck) {
            *held.entry(*preset).or_default() += 1;
        }
    }
    let counts: Vec<u64> = presets
        .iter()
        .map(|p| held.get(p).copied().unwrap_or(0))
        .collect();
    let deck_count = rest_label.iter().copied().max().map_or(0, |m| m + 1);
    let mut members_of: Vec<Vec<usize>> = vec![Vec::new(); deck_count];
    for (k, &label) in rest_label.iter().enumerate() {
        members_of[label].push(k);
    }
    let mut synthetic = Vec::with_capacity(deck_count);
    for members in &members_of {
        let member_raw: Vec<i64> = members.iter().map(|&k| rest_raw[k]).collect();
        let member_first: Vec<i64> = members.iter().map(|&k| rest_first[k]).collect();
        let deck_first = member_first
            .iter()
            .copied()
            .min()
            .expect("deck has members");
        let preset = deck_preset(deck_first, &presets, &counts);
        synthetic.push(SyntheticDeck {
            preset,
            preset_ms: preset.unwrap_or(DEFAULT_PRESET_CREATION_MS),
            deck_ms: deck_creation_ms(&member_raw, &member_first, inputs.user_first_ms),
        });
    }
    let mut rest_position = 0;
    let cards = (0..deleted.len())
        .map(|i| {
            let deck = match borrowed[i] {
                Some(deck) => ReconstructedDeck::Borrowed(deck),
                None => {
                    let label = rest_label[rest_position];
                    rest_position += 1;
                    ReconstructedDeck::Synthetic(label)
                }
            };
            ReconstructedCard {
                cid: deleted[i],
                note_label: note_label[i],
                note_ms: note_ms[note_label[i]],
                deck,
            }
        })
        .collect();
    Reconstruction {
        cards,
        decks: synthetic,
        notes: note_ms.len(),
        borrowed: borrowed.iter().filter(|b| b.is_some()).count(),
    }
}
