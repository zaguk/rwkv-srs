//! Development-only, feature-only replay. Uses the production preparation and
//! publication primitives, without fabricating neural state to satisfy queries.

use super::*;

pub(crate) struct FeatureEvidence {
    pub stored: [f32; STORED_WIDTH],
    pub encoded: [f32; INPUT_WIDTH],
    pub ids: [i64; STREAMS],
    pub day: i64,
    pub first_day: i64,
    pub query: bool,
}

impl RuntimeState {
    pub(crate) fn qualify_feature_answer(
        &mut self,
        model: &V5oOracle,
        answer: Answer,
    ) -> Result<Vec<FeatureEvidence>> {
        let metadata = self.metadata(answer.card_id)?;
        let prepared = self.prepare_answer_inputs(model, metadata, answer)?;
        let mut result = Vec::with_capacity(2);
        for query in [true, false] {
            if query && !prepared.eligible {
                continue;
            }
            let context = if query {
                TimingContext {
                    is_original_first_review: false,
                    ..prepared.context
                }
            } else {
                prepared.context
            };
            let timing = if query {
                self.timing.query(context)?
            } else {
                self.timing.answer(context, prepared.observation)?
            };
            let identity = prepared.encoding.row;
            result.push(FeatureEvidence {
                stored: self.stored_features(context, &timing, query)?,
                encoded: self.features(context, timing.clone(), identity, query)?,
                ids: identity.state_ids,
                day: timing.day_offset,
                first_day: timing.first_day_offset,
                query,
            });
        }
        // This isolated runtime is never exposed as a usable neural checkpoint.
        self.encoding.publish(prepared.encoding)?;
        self.retained.publish(prepared.retained);
        self.timing.publish(prepared.timing);
        self.history = prepared.history;
        Ok(result)
    }
}
