//! V3o: V2o's inputs and a sixth recurrent stream, the creation block.
//!
//! The input front end is V2o's (`crate::v2o`), unchanged. This module holds
//! what is new: the block rule and the block state of a runtime.

pub(crate) mod blocks;
pub(crate) mod qualification;

pub(crate) const MODEL_FORMAT: &str =
    "srs_rwkv_v3_acd_round_robin_creation_block_stream_four_rating_v1";
/// V3o reads V2o's 166 encoded columns unchanged.
pub(crate) const INPUT_SCHEMA: &str = crate::v2o::INPUT_SCHEMA;
pub(crate) const FEATURE_STATE_SCHEMA: &str = "v3o_raw_collection_creation_block_feature_state_v1";
pub(crate) const OUTPUT_SCHEMA: &str = "v3o_immediate_four_rating_pass_probability_v1";
/// The artifact's stream metadata, as `scripts/convert_v3o_weights.py`
/// writes it. The loader requires these exact values; the stream layout in
/// `crate::weights` is checked against them by a unit test.
pub(crate) const STREAMS: &str = "card_id,deck_id,note_id,block_id,preset_id,user_id";
pub(crate) const STREAM_DEPTHS: &str = "3,4,2,2,3,4";
pub(crate) const STREAM_SCHEDULE: &str = "front_loaded_round_robin_v1";
/// The memory update of the model's time-mixing layers
/// (`crate::weights::MemoryUpdate::SymmetricErase`) and the cards its training
/// cut into blocks. Both belong to the weights and neither shows in the
/// tensors: the earlier V3o model (RWKV-7's update, blocks over the reviewed
/// cards only) has the same 555 tensors, so the loader requires these values.
pub(crate) const MEMORY_UPDATE: &str = "symmetric_erase_v1";
pub(crate) const TRAINING_BLOCK_POPULATION: &str = "every_card_of_the_collection";
/// Empty marker tensors of the training lineage.
pub(crate) const SCHEMA_MARKERS: [&str; 3] = [
    crate::v2o::SCHEMA_MARKER,
    "_v3_a_interleaved_round_robin_streams_v1",
    "_v3_acd_creation_block_stream_v1",
];
pub(crate) const TENSOR_COUNT: usize = 555;
pub(crate) const PARAMETER_COUNT: usize = 2_785_556;

#[cfg(test)]
mod online_tests;
