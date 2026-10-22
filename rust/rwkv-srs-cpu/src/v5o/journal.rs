//! First-before map entries shared by bounded scalar and batch rollback.

use std::collections::BTreeMap;

pub(super) struct MapJournal<K, V>(BTreeMap<K, Option<V>>);

impl<K, V> Default for MapJournal<K, V> {
    fn default() -> Self {
        Self(BTreeMap::new())
    }
}

impl<K: Ord, V> MapJournal<K, V> {
    pub fn keys(&self) -> impl ExactSizeIterator<Item = &K> {
        self.0.keys()
    }
    /// Distinguish an untouched key from a first-before absence.
    pub fn first_before(&self, key: &K) -> Option<&Option<V>> {
        self.0.get(key)
    }
    pub fn record(&mut self, (key, previous): (K, Option<V>)) {
        // Later versions of the same entry are discarded immediately. In
        // particular, a repeated user stream never retains one tensor copy
        // per review in a large replay batch.
        self.0.entry(key).or_insert(previous);
    }

    pub fn restore(self, target: &mut BTreeMap<K, V>) {
        for (key, previous) in self.into_entries() {
            match previous {
                Some(previous) => {
                    target.insert(key, previous);
                }
                None => {
                    target.remove(&key);
                }
            }
        }
    }

    /// Consume first-before entries for a nested-state restoration strategy.
    pub fn into_entries(self) -> impl Iterator<Item = (K, Option<V>)> {
        self.0.into_iter()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn repeated_touches_retain_only_the_first_previous_value() {
        let mut target = BTreeMap::from([(1, 3)]);
        let mut journal = MapJournal::default();
        assert_eq!(journal.first_before(&1), None);
        journal.record((1, target.insert(1, 4)));
        journal.record((1, target.insert(1, 5)));
        journal.record((2, target.insert(2, 9)));
        journal.record((2, target.insert(2, 10)));
        assert_eq!(journal.first_before(&1), Some(&Some(3)));
        assert_eq!(journal.first_before(&2), Some(&None));
        assert_eq!(journal.0.len(), 2);
        journal.restore(&mut target);
        assert_eq!(target, BTreeMap::from([(1, 3)]));
    }
}
