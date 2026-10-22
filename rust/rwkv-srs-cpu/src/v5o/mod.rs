//! Retained-card V5o implementation. Encoded-row qualification precedes the
//! integration of raw features, public lifecycle and optimized executors.

mod compact;
mod encoding;
mod features;
pub(crate) mod history;
mod journal;
mod learned_state;
mod normalization;
mod oracle;
#[cfg(any(test, feature = "v5o-qualification"))]
mod population;
#[cfg(any(test, feature = "v5o-qualification"))]
mod qualification;
mod retained;
#[cfg(any(test, feature = "v5o-qualification"))]
mod retained_qualification;
pub(crate) mod runtime;
mod timing;
pub(crate) mod weights;

pub(crate) use oracle::V5oOracle;
#[cfg(any(test, feature = "v5o-qualification"))]
pub use population::replay_population_user;
#[cfg(any(test, feature = "v5o-qualification"))]
pub use population::replay_population_user_with_reference_state;
#[cfg(any(test, feature = "v5o-qualification"))]
pub use qualification::qualify_bundle;
#[cfg(any(test, feature = "v5o-qualification"))]
pub use qualification::qualify_gpu_bundle;
pub(crate) use retained::CardMetadata;
#[cfg(any(test, feature = "v5o-qualification"))]
pub use retained_qualification::qualify_retained_summaries;

/// Every query clock uses the same prior committed user finish for a short
/// transition. Widen the subtraction to preserve signed-i64 endpoints.
pub fn query_context_time(start_ms: i64, previous_finish_ms: Option<i64>) -> i64 {
    match previous_finish_ms {
        Some(previous) if i128::from(start_ms) - i128::from(previous) < 300_000 => previous,
        _ => start_ms,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn query_clock_has_an_exact_boundary_and_no_overflow() {
        for gap in [-1000, 0, 1, 299_999, 300_000, 300_001, 86_400_000] {
            let finish = 1_700_000_000_000;
            assert_eq!(
                query_context_time(finish + gap, Some(finish)),
                if gap < 300_000 { finish } else { finish + gap }
            );
            assert_eq!(query_context_time(finish + gap, None), finish + gap);
        }
        assert_eq!(query_context_time(i64::MAX, Some(i64::MIN)), i64::MAX);
        assert_eq!(query_context_time(i64::MIN, Some(i64::MAX)), i64::MAX);
    }
}
