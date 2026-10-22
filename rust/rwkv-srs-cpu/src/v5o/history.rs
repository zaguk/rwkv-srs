//! V5o's versioned raw-input history chain. Hash the normalized integer inputs
//! once, beside feature preparation, and publish/undo it with the model state.

use anyhow::{bail, Result};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use super::retained::CardMetadata;
use super::runtime::Answer;

pub(crate) const CANONICALIZATION: &str = "rwkv-p-v5o-review-le-v1";
pub(crate) const HISTORY_VERSION: u32 = 3;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct HistoryState {
    pub digest: [u8; 32],
    pub count: u64,
    pub last_review_id: Option<i64>,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn history_codec_rejects_malformed_or_inconsistent_metadata() {
        let empty = HistoryState::default();
        assert_eq!(
            HistoryState::from_hex(0, None, &empty.hex_digest()).unwrap(),
            empty
        );
        for (count, last, digest) in [
            (0, Some(1), "00".repeat(32)),
            (1, None, "00".repeat(32)),
            (0, None, "01".repeat(32)),
            (0, None, "é".repeat(32)),
            (0, None, "0".repeat(63)),
        ] {
            assert!(HistoryState::from_hex(count, last, &digest).is_err());
        }
    }
}

impl HistoryState {
    pub fn advance(self, metadata: CardMetadata, answer: Answer, phase: i64) -> Result<Self> {
        let count = self.count.checked_add(1).ok_or_else(|| {
            anyhow::anyhow!("V5o history count exceeds the unsigned-64-bit range")
        })?;
        let mut hash = Sha256::new();
        hash.update(self.digest);
        hash.update(CANONICALIZATION.as_bytes());
        hash.update(answer.review_id.to_le_bytes());
        hash.update(metadata.card_id.to_le_bytes());
        for value in [
            metadata.note_id,
            metadata.deck_id,
            metadata.preset_id,
            metadata.card_creation_ms,
        ] {
            hash.update([u8::from(value.is_some())]);
            hash.update(value.unwrap_or(0).to_le_bytes());
        }
        for value in [
            answer.start_ms,
            answer.finish_ms,
            answer.duration_ms,
            answer.source_ordinal,
            phase,
        ] {
            hash.update(value.to_le_bytes());
        }
        hash.update([answer.rating, u8::from(answer.is_original_first_review)]);
        // Scheduler state is intentionally absent: V5o ignores it completely.
        Ok(Self {
            digest: hash.finalize().into(),
            count,
            last_review_id: Some(answer.review_id),
        })
    }

    pub fn hex_digest(self) -> String {
        const HEX: &[u8; 16] = b"0123456789abcdef";
        let mut result = String::with_capacity(64);
        for byte in self.digest {
            result.push(HEX[(byte >> 4) as usize] as char);
            result.push(HEX[(byte & 15) as usize] as char);
        }
        result
    }

    pub fn from_hex(count: u64, last_review_id: Option<i64>, digest: &str) -> Result<Self> {
        if digest.len() != 64 || !digest.bytes().all(|b| b.is_ascii_hexdigit()) {
            bail!("V5o history digest must contain exactly 64 hexadecimal characters");
        }
        let mut bytes = [0; 32];
        for (index, byte) in bytes.iter_mut().enumerate() {
            *byte = u8::from_str_radix(&digest[index * 2..index * 2 + 2], 16)?;
        }
        if (count == 0) != last_review_id.is_none() || (count == 0 && bytes != [0; 32]) {
            bail!("V5o empty history metadata is inconsistent");
        }
        Ok(Self {
            digest: bytes,
            count,
            last_review_id,
        })
    }
}
