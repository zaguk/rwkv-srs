//! Compare canonical JSON without retaining a second complete serialization.

use std::io::{self, BufWriter, Write};

use anyhow::Result;
use serde::Serialize;

const BUFFER_BYTES: usize = 64 * 1024;

struct Comparison<'a> {
    expected: &'a [u8],
    offset: usize,
    matches: bool,
}

impl Write for Comparison<'_> {
    fn write(&mut self, bytes: &[u8]) -> io::Result<usize> {
        if let Some(end) = self.offset.checked_add(bytes.len()) {
            self.matches &= self.expected.get(self.offset..end) == Some(bytes);
            self.offset = end;
        } else {
            self.matches = false;
            self.offset = usize::MAX;
        }
        // Finish serialization even on mismatch, preserving propagation of
        // serializer errors just as the old full-vector comparison did.
        Ok(bytes.len())
    }

    fn flush(&mut self) -> io::Result<()> {
        Ok(())
    }
}

pub(super) fn matches(value: &impl Serialize, expected: &[u8]) -> Result<bool> {
    let mut comparison = Comparison {
        expected,
        offset: 0,
        matches: true,
    };
    // Buffer short serializer writes, but do not over-allocate for tiny or
    // empty metadata. The original input and parsed value remain borrowed.
    let mut writer = BufWriter::with_capacity(expected.len().min(BUFFER_BYTES), &mut comparison);
    serde_json::to_writer(&mut writer, value)?;
    writer.flush()?;
    drop(writer);
    Ok(comparison.matches && comparison.offset == expected.len())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn comparison_is_exact_across_buffer_boundaries_and_length_mismatches() {
        for length in [
            0,
            1,
            127,
            BUFFER_BYTES - 1,
            BUFFER_BYTES,
            BUFFER_BYTES + 1,
            2 * BUFFER_BYTES + 37,
        ] {
            let value = serde_json::json!({
                "text": "é\n\\\"".to_owned() + &"x".repeat(length),
                "values": [null, false, -0.0, 1.001, 1e20],
            });
            let expected = serde_json::to_vec(&value).unwrap();
            assert!(matches(&value, &expected).unwrap());
            assert!(!matches(&value, &[]).unwrap());
            assert!(!matches(&value, &expected[..expected.len() - 1]).unwrap());
            let mut extra = expected.clone();
            extra.push(b' ');
            assert!(!matches(&value, &extra).unwrap());
            for offset in [0, expected.len() / 2, expected.len() - 1] {
                let mut changed = expected.clone();
                changed[offset] ^= 1;
                assert!(!matches(&value, &changed).unwrap());
            }
        }
    }

    #[test]
    fn comparison_propagates_serializer_errors_and_handles_offset_overflow() {
        struct Failing;
        impl Serialize for Failing {
            fn serialize<S: serde::Serializer>(
                &self,
                serializer: S,
            ) -> std::result::Result<S::Ok, S::Error> {
                use serde::ser::SerializeSeq;
                let mut sequence = serializer.serialize_seq(None)?;
                sequence.serialize_element("partial output before failure")?;
                Err(serde::ser::Error::custom("injected serializer failure"))
            }
        }
        assert!(matches(&Failing, b"")
            .unwrap_err()
            .to_string()
            .contains("injected"));
        let mut comparison = Comparison {
            expected: b"",
            offset: usize::MAX - 1,
            matches: true,
        };
        comparison.write_all(b"overflow").unwrap();
        assert!(!comparison.matches);
        assert_eq!(comparison.offset, usize::MAX);
        comparison.write_all(b"again").unwrap();
        assert!(!comparison.matches);
    }
}
