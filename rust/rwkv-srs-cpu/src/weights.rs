use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::path::{Path, PathBuf};

use candle_core::{DType, Device, Tensor};
use safetensors::{Dtype as SafeDType, SafeTensors};
use sha2::{Digest, Sha256};
use thiserror::Error;

pub(crate) const D_MODEL: usize = 128;
pub(crate) const N_HEADS: usize = 4;
pub(crate) const HEAD_SIZE: usize = D_MODEL / N_HEADS;
pub(crate) const CARD_FEATURES_DIM: usize = 92;
pub(crate) const FEATURES_FC_DIM: usize = 4 * D_MODEL;
pub(crate) const HEAD_DIM: usize = 4 * D_MODEL;
pub(crate) const NUM_CURVES: usize = 128;
pub(crate) const NUM_POINTS: usize = 128;
const EXPECTED_PARAMETER_COUNT: usize = 2_762_884;

pub const V1_MODEL_FORMAT: &str = "srs_rwkv_curve_and_rating_v1";
pub const V1_MODEL_INPUT_SCHEMA: &str = "v1_scheduler_context_92_v1";
pub const V1_FEATURE_STATE_SCHEMA: &str = "v1_deterministic_feature_state_v1";
pub const V1_OUTPUT_SCHEMA: &str = "v1_curve_ahead_rating_probability_v1";

/// The `canonical_version` of artifacts of the removed V5o model.
const REMOVED_V5O_VERSION: &str = "v5o";
/// Why an artifact or a checkpoint of the removed V5o model is refused.
pub(crate) const V5O_REMOVED_MESSAGE: &str =
    "V5o is no longer supported; RWKV-SRS 0.1.2 was the last release with it. V2o supersedes it";

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ModelVersion {
    V1,

    /// `v2-xabdfhijklmn-w1-9000`: V1's network with 166 inputs and no curve heads.
    V2o,

    /// `v3-acd-sym-w1-9900`: V2o's inputs, a sixth stream per creation block,
    /// the streams' layers visited in round robin, and the symmetric erase as
    /// each layer's memory update (`MemoryUpdate::SymmetricErase`).
    V3o,
}

impl ModelVersion {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::V1 => "v1",

            Self::V2o => "v2o",

            Self::V3o => "v3o",
        }
    }

    /// The model's name in messages.
    pub const fn label(self) -> &'static str {
        match self {
            Self::V1 => "V1",
            Self::V2o => "V2o",
            Self::V3o => "V3o",
        }
    }

    /// Whether the model reads V2o's raw-collection inputs and so runs on
    /// V2o's runtime (`model::v2o_runtime`): V2o itself and V3o.
    pub const fn reads_raw_collection(self) -> bool {
        matches!(self, Self::V2o | Self::V3o)
    }

    pub fn parse(value: &str) -> Option<Self> {
        match value {
            "v1" => Some(Self::V1),
            "v2o" => Some(Self::V2o),
            "v3o" => Some(Self::V3o),
            _ => None,
        }
    }
}

impl std::fmt::Display for ModelVersion {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.as_str())
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ModelOutputKind {
    RetrievabilityCurveAndRatingProbabilities,
    ImmediatePassProbability,
}

impl ModelOutputKind {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::RetrievabilityCurveAndRatingProbabilities => {
                "retrievability_curve_and_rating_probabilities"
            }
            Self::ImmediatePassProbability => "immediate_pass_probability",
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ModelCapabilities {
    pub feature_width: usize,
    pub supports_curves: bool,
    pub output_kind: ModelOutputKind,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ModelArtifactIdentity {
    pub model_version: ModelVersion,
    pub model_format: String,
    pub model_input_schema: String,
    pub feature_state_schema: String,
    pub output_schema: String,
    pub artifact_sha256: String,
    pub source_checkpoint_sha256: Option<String>,
    pub source_weights_sha256: Option<String>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ModelArtifactInfo {
    pub identity: ModelArtifactIdentity,
    pub capabilities: ModelCapabilities,
    pub tensor_count: usize,
    pub parameter_count: usize,
    pub artifact_size_bytes: u64,
}

pub(crate) const MODULE_CONFIGS: [ModuleConfig; 5] = [
    ModuleConfig {
        n_layers: 3,
        channel_mixer_factor_num: 3,
        channel_mixer_factor_den: 2,
    },
    ModuleConfig {
        n_layers: 4,
        channel_mixer_factor_num: 2,
        channel_mixer_factor_den: 1,
    },
    ModuleConfig {
        n_layers: 2,
        channel_mixer_factor_num: 3,
        channel_mixer_factor_den: 2,
    },
    ModuleConfig {
        n_layers: 3,
        channel_mixer_factor_num: 2,
        channel_mixer_factor_den: 1,
    },
    ModuleConfig {
        n_layers: 4,
        channel_mixer_factor_num: 2,
        channel_mixer_factor_den: 1,
    },
];

/// V3o's six streams in `rwkv_modules` order: card, deck, note, creation
/// block, preset, user. The block stream has the note stream's shape.
pub(crate) const V3O_MODULE_CONFIGS: [ModuleConfig; 6] = [
    MODULE_CONFIGS[0],
    MODULE_CONFIGS[1],
    MODULE_CONFIGS[2],
    MODULE_CONFIGS[2],
    MODULE_CONFIGS[3],
    MODULE_CONFIGS[4],
];

/// What a recurrent stream keeps one memory per.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub(crate) enum StreamKind {
    Card,
    Deck,
    Note,
    /// A creation block (V3o).
    Block,
    Preset,
    /// One memory for the whole user.
    User,
}

impl StreamKind {
    /// The stream's name in a model's `streams` metadata.
    #[cfg(test)]
    pub(crate) fn metadata_name(self) -> &'static str {
        match self {
            Self::Card => "card_id",
            Self::Deck => "deck_id",
            Self::Note => "note_id",
            Self::Block => "block_id",
            Self::Preset => "preset_id",
            Self::User => "user_id",
        }
    }
}

/// How a time-mixing layer updates and reads its memory `S` (per head) from
/// the row's receptance `r`, decay `w`, erase strength `a`, key `kd` and
/// value `v`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum MemoryUpdate {
    /// RWKV-7 as published (V1, V2o): measure along `kd`, remove and write
    /// along `a * kd`, read with `r`.
    /// `S' = S diag(w) - (S kd)(a kd)^T + v (a kd)^T`, `out = S' r`.
    #[default]
    Rwkv7,
    /// The symmetric erase (V3o): one key `c = sqrt(a) * kd` measures,
    /// removes and writes, and the read-out uses `sqrt(a) * r`.
    /// `S' = S diag(w) - (S c) c^T + v c^T`, `out = S' (sqrt(a) r)`.
    /// A row's transition `diag(w) - c c^T` is symmetric with every
    /// eigenvalue below 1, so no row lengthens the memory. The layer's bonus
    /// term keeps `r` and `a * kd`.
    SymmetricErase,
}

/// The order in which a row goes through the layers of the streams.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum StreamSchedule {
    /// Every stream's whole stack before the next stream (V1, V2o).
    Stacked,
    /// Round r runs layer r of every stream that is deep enough, in stream
    /// order (V3o).
    RoundRobin,
}

/// The recurrent streams of a rating network, in `rwkv_modules` order, and
/// the order of their layers.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct StreamLayout {
    pub(crate) kinds: &'static [StreamKind],
    pub(crate) configs: &'static [ModuleConfig],
    pub(crate) schedule: StreamSchedule,
    /// The memory update of every time-mixing layer of the network.
    pub(crate) memory_update: MemoryUpdate,
}

/// V1 and V2o: five streams, one stack after another.
pub(crate) const STACKED_FIVE_STREAMS: StreamLayout = StreamLayout {
    kinds: &[
        StreamKind::Card,
        StreamKind::Deck,
        StreamKind::Note,
        StreamKind::Preset,
        StreamKind::User,
    ],
    configs: &MODULE_CONFIGS,
    schedule: StreamSchedule::Stacked,
    memory_update: MemoryUpdate::Rwkv7,
};

/// V3o: six streams in round robin, with the symmetric erase.
pub(crate) const ROUND_ROBIN_SIX_STREAMS: StreamLayout = StreamLayout {
    kinds: &[
        StreamKind::Card,
        StreamKind::Deck,
        StreamKind::Note,
        StreamKind::Block,
        StreamKind::Preset,
        StreamKind::User,
    ],
    configs: &V3O_MODULE_CONFIGS,
    schedule: StreamSchedule::RoundRobin,
    memory_update: MemoryUpdate::SymmetricErase,
};

impl StreamLayout {
    /// The `(stream, layer)` visits of one row, in execution order. This is
    /// the only place the order is derived; nothing lists the visits by hand.
    pub(crate) fn visits(&self) -> Vec<(usize, usize)> {
        let depths = self.configs.iter().map(|config| config.n_layers);
        match self.schedule {
            StreamSchedule::Stacked => depths
                .enumerate()
                .flat_map(|(stream, depth)| (0..depth).map(move |layer| (stream, layer)))
                .collect(),
            StreamSchedule::RoundRobin => {
                let depths: Vec<usize> = depths.collect();
                let rounds = depths.iter().copied().max().unwrap_or(0);
                (0..rounds)
                    .flat_map(|layer| {
                        depths
                            .iter()
                            .enumerate()
                            .filter(move |(_, &depth)| layer < depth)
                            .map(move |(stream, _)| (stream, layer))
                    })
                    .collect()
            }
        }
    }

    pub(crate) fn stream(&self, kind: StreamKind) -> Option<usize> {
        self.kinds.iter().position(|&k| k == kind)
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TensorSpec {
    pub name: String,
    pub shape: Vec<usize>,
    pub dtype: DType,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ShapeMismatch {
    pub key: String,
    pub expected: Vec<usize>,
    pub actual: Vec<usize>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DTypeMismatch {
    pub key: String,
    pub expected: String,
    pub actual: String,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct WeightValidationReport {
    pub source: PathBuf,
    pub expected_key_count: usize,
    pub loaded_key_count: usize,
    pub missing_keys: Vec<String>,
    pub unexpected_keys: Vec<String>,
    pub shape_mismatches: Vec<ShapeMismatch>,
    pub dtype_mismatches: Vec<DTypeMismatch>,
}

impl WeightValidationReport {
    pub fn ok(&self) -> bool {
        self.missing_keys.is_empty()
            && self.unexpected_keys.is_empty()
            && self.shape_mismatches.is_empty()
            && self.dtype_mismatches.is_empty()
    }
}

#[derive(Debug)]
pub struct LoadedWeights {
    pub tensors: BTreeMap<String, Tensor>,
    pub validation: WeightValidationReport,
    pub artifact: ModelArtifactInfo,
}

impl LoadedWeights {
    pub fn tensor_count(&self) -> usize {
        self.tensors.len()
    }
}

/// An immutable handoff from the artifact loader to a typed model owner.
///
/// Only this module can construct the wrapper, after schema/dtype and finite
/// validation of the same bytes used to create its tensors and identity. The
/// public `LoadedWeights` remains mutable for its existing callers, so it must
/// not be accepted as evidence that a later tensor set is still validated.
#[derive(Debug)]
pub(crate) struct ValidatedLoadedWeights {
    loaded: LoadedWeights,
}

impl ValidatedLoadedWeights {
    pub(crate) fn artifact(&self) -> &ModelArtifactInfo {
        &self.loaded.artifact
    }

    /// Consume the validated handoff. Exposing the mutable tensor map erases
    /// the provenance; there is intentionally no inverse public constructor.
    pub(crate) fn into_loaded_weights(self) -> LoadedWeights {
        self.loaded
    }
}

#[derive(Debug, Error)]
pub enum WeightLoadError {
    #[error("failed to read safetensors checkpoint {path}: {source}")]
    Read {
        path: PathBuf,
        #[source]
        source: std::io::Error,
    },
    #[error("failed to parse safetensors checkpoint {path}: {source}")]
    Parse {
        path: PathBuf,
        #[source]
        source: safetensors::SafeTensorError,
    },
    #[error("invalid model artifact metadata for {path}: {message}")]
    ArtifactMetadata { path: PathBuf, message: String },
    #[error("model tensor {tensor} in {path} contains a non-finite parameter")]
    NonFiniteTensor { path: PathBuf, tensor: String },
    #[error("{0}")]
    Validation(Box<WeightValidationError>),
    #[error(
        "model artifact {path} is recognized as {model_version}, but that model version is not accepted by this loader"
    )]
    RecognizedButUnsupported {
        path: PathBuf,
        model_version: ModelVersion,
    },
    #[error("failed to load safetensors checkpoint {path} through Candle: {source}")]
    CandleLoad {
        path: PathBuf,
        #[source]
        source: candle_core::Error,
    },
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct WeightValidationError {
    pub report: WeightValidationReport,
}

impl std::fmt::Display for WeightValidationError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let report = &self.report;
        writeln!(
            f,
            "weight validation failed for {}: expected {} keys, loaded {} keys",
            report.source.display(),
            report.expected_key_count,
            report.loaded_key_count
        )?;
        if !report.missing_keys.is_empty() {
            writeln!(f, "missing keys: {}", preview(&report.missing_keys, 12))?;
        }
        if !report.unexpected_keys.is_empty() {
            writeln!(
                f,
                "unexpected keys: {}",
                preview(&report.unexpected_keys, 12)
            )?;
        }
        if !report.shape_mismatches.is_empty() {
            writeln!(
                f,
                "shape mismatches: {}",
                preview_shape_mismatches(&report.shape_mismatches, 6)
            )?;
        }
        if !report.dtype_mismatches.is_empty() {
            writeln!(
                f,
                "dtype mismatches: {}",
                preview_dtype_mismatches(&report.dtype_mismatches, 6)
            )?;
        }
        Ok(())
    }
}

impl std::error::Error for WeightValidationError {}

pub fn expected_weight_specs() -> BTreeMap<String, TensorSpec> {
    let specs = rating_network_specs(CARD_FEATURES_DIM, true, &MODULE_CONFIGS);
    debug_assert_eq!(specs.len(), 504);
    debug_assert_eq!(parameter_count_from_specs(&specs), EXPECTED_PARAMETER_COUNT);
    specs
}

/// V2o: V1's network with a 166-wide first layer, no curve heads, and the
/// empty schema marker.
pub fn expected_v2o_specs() -> BTreeMap<String, TensorSpec> {
    let mut specs = rating_network_specs(crate::v2o::ENCODED_WIDTH, false, &MODULE_CONFIGS);
    specs.insert(
        crate::v2o::SCHEMA_MARKER.into(),
        TensorSpec {
            name: crate::v2o::SCHEMA_MARKER.into(),
            shape: vec![0],
            dtype: DType::U8,
        },
    );
    debug_assert_eq!(specs.len(), 493);
    specs
}

/// V3o: V2o's network with six streams, and the three empty schema markers.
pub fn expected_v3o_specs() -> BTreeMap<String, TensorSpec> {
    let mut specs = rating_network_specs(crate::v2o::ENCODED_WIDTH, false, &V3O_MODULE_CONFIGS);
    for marker in crate::v3o::SCHEMA_MARKERS {
        specs.insert(
            marker.into(),
            TensorSpec {
                name: marker.into(),
                shape: vec![0],
                dtype: DType::U8,
            },
        );
    }
    debug_assert_eq!(specs.len(), crate::v3o::TENSOR_COUNT);
    debug_assert_eq!(
        parameter_count_from_specs(&specs),
        crate::v3o::PARAMETER_COUNT
    );
    specs
}

/// V1's four-rating network for a given input width, with or without the
/// curve heads, over the given streams.
fn rating_network_specs(
    feature_width: usize,
    curves: bool,
    modules: &[ModuleConfig],
) -> BTreeMap<String, TensorSpec> {
    let mut specs = BTreeMap::new();

    add_linear(
        &mut specs,
        "features2card.0",
        FEATURES_FC_DIM,
        feature_width,
        true,
    );
    add_layer_norm(&mut specs, "features2card.2", FEATURES_FC_DIM);
    add_linear(
        &mut specs,
        "features2card.3",
        D_MODEL,
        FEATURES_FC_DIM,
        true,
    );

    for (module_index, config) in modules.iter().enumerate() {
        for layer_index in 0..config.n_layers {
            add_rwkv_block(&mut specs, module_index, layer_index, *config);
        }
    }

    add_layer_norm(&mut specs, "prehead_norm", D_MODEL);
    if curves {
        add_linear(&mut specs, "head_ahead_logits.0", HEAD_DIM, D_MODEL, true);
        add_linear(&mut specs, "head_w.0", D_MODEL, D_MODEL, true);
        add_layer_norm(&mut specs, "head_w.2", D_MODEL);
        add_linear(&mut specs, "head_w.4", HEAD_DIM, D_MODEL, true);
    }
    add_linear(&mut specs, "head_p.0", HEAD_DIM, D_MODEL, true);
    if curves {
        add_linear(&mut specs, "ahead_linear", NUM_POINTS, HEAD_DIM, true);
        add_linear(&mut specs, "w_linear", NUM_CURVES, HEAD_DIM, true);
    }
    add_linear(&mut specs, "p_linear", 4, HEAD_DIM, true);
    specs
}

pub fn expected_parameter_count() -> usize {
    EXPECTED_PARAMETER_COUNT
}

pub fn parameter_count_from_specs(specs: &BTreeMap<String, TensorSpec>) -> usize {
    specs
        .values()
        .map(|spec| spec.shape.iter().product::<usize>())
        .sum()
}

pub fn validate_safetensors_file<P: AsRef<Path>>(
    path: P,
) -> Result<WeightValidationReport, WeightLoadError> {
    let path = path.as_ref();
    let data = fs::read(path).map_err(|source| WeightLoadError::Read {
        path: path.to_path_buf(),
        source,
    })?;
    let safetensors = SafeTensors::deserialize(&data).map_err(|source| WeightLoadError::Parse {
        path: path.to_path_buf(),
        source,
    })?;

    let loaded = safetensors
        .tensors()
        .into_iter()
        .map(|(name, view)| {
            (
                name,
                LoadedTensorMeta {
                    shape: view.shape().to_vec(),
                    dtype: safe_dtype_name(view.dtype()),
                },
            )
        })
        .collect::<BTreeMap<_, _>>();

    let validation = validate_loaded_meta(path, &expected_weight_specs(), &loaded);
    if validation.ok() {
        validate_finite_model_parameters(path, &safetensors)?;
    }
    Ok(validation)
}

/// Inspect and validate a runtime model artifact without constructing model
/// tensors or executing either model implementation.
///
/// Legacy V1 artifacts are identified only by their complete 504-tensor
/// schema. Every other artifact must carry its complete authoritative identity
/// metadata in addition to matching its complete tensor schema. This
/// intentionally never guesses a model version from a filename or a single
/// dimension.
pub fn inspect_model_artifact<P: AsRef<Path>>(
    path: P,
) -> Result<ModelArtifactInfo, WeightLoadError> {
    let path = path.as_ref();
    let (_, artifact) = read_and_inspect_model_artifact(path)?;
    Ok(artifact)
}

fn read_and_inspect_model_artifact(
    path: &Path,
) -> Result<(Vec<u8>, ModelArtifactInfo), WeightLoadError> {
    let data = fs::read(path).map_err(|source| WeightLoadError::Read {
        path: path.to_path_buf(),
        source,
    })?;
    let artifact = inspect_model_artifact_bytes(path, &data)?;
    Ok((data, artifact))
}

pub fn load_rwkv_srs_weights<P: AsRef<Path>>(path: P) -> Result<LoadedWeights, WeightLoadError> {
    load_rwkv_srs_weights_with_expected_version(path.as_ref(), Some(ModelVersion::V1))
        .map(ValidatedLoadedWeights::into_loaded_weights)
}

/// Load either supported artifact schema after resolving authoritative model
/// metadata from the same byte buffer used to construct Candle tensors.
pub(crate) fn load_any_rwkv_srs_weights<P: AsRef<Path>>(
    path: P,
) -> Result<ValidatedLoadedWeights, WeightLoadError> {
    load_rwkv_srs_weights_with_expected_version(path.as_ref(), None)
}

fn load_rwkv_srs_weights_with_expected_version(
    path: &Path,
    expected_version: Option<ModelVersion>,
) -> Result<ValidatedLoadedWeights, WeightLoadError> {
    // Keep validation, identity hashing, and Candle tensor construction tied to
    // one immutable byte buffer. Reopening the path here would allow a
    // concurrently replaced file to produce weights that do not match the
    // identity stored on the runtime and in its checkpoints.
    let (data, artifact) = read_and_inspect_model_artifact(path)?;
    if let Some(expected_version) = expected_version {
        if artifact.identity.model_version != expected_version {
            return Err(WeightLoadError::RecognizedButUnsupported {
                path: path.to_path_buf(),
                model_version: artifact.identity.model_version,
            });
        }
    }

    let loaded = candle_core::safetensors::load_buffer(&data, &Device::Cpu).map_err(|source| {
        WeightLoadError::CandleLoad {
            path: path.to_path_buf(),
            source,
        }
    })?;
    let tensors = loaded.into_iter().collect::<BTreeMap<_, _>>();
    let expected_specs = match artifact.identity.model_version {
        ModelVersion::V1 => expected_weight_specs(),

        ModelVersion::V2o => expected_v2o_specs(),

        ModelVersion::V3o => expected_v3o_specs(),
    };
    let loaded_validation = validate_loaded_tensors(path, &expected_specs, &tensors);
    if !loaded_validation.ok() {
        return Err(WeightLoadError::Validation(Box::new(
            WeightValidationError {
                report: loaded_validation,
            },
        )));
    }
    let validation = loaded_validation;

    Ok(ValidatedLoadedWeights {
        loaded: LoadedWeights {
            tensors,
            validation,
            artifact,
        },
    })
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct ModuleConfig {
    pub(crate) n_layers: usize,
    pub(crate) channel_mixer_factor_num: usize,
    pub(crate) channel_mixer_factor_den: usize,
}

impl ModuleConfig {
    pub(crate) fn channel_dim(self) -> usize {
        D_MODEL * self.channel_mixer_factor_num / self.channel_mixer_factor_den
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct LoadedTensorMeta {
    shape: Vec<usize>,
    dtype: String,
}

fn inspect_model_artifact_bytes(
    path: &Path,
    data: &[u8],
) -> Result<ModelArtifactInfo, WeightLoadError> {
    let safetensors = SafeTensors::deserialize(data).map_err(|source| WeightLoadError::Parse {
        path: path.to_path_buf(),
        source,
    })?;
    let metadata = read_safetensors_metadata(path, data)?;
    let model_version = resolve_model_version(path, &metadata)?;
    let (expected, identity_fields, capabilities, source_checkpoint_sha256) = match model_version {
        ModelVersion::V1 => {
            validate_v1_metadata(path, &metadata)?;
            (
                expected_weight_specs(),
                (
                    V1_MODEL_FORMAT,
                    V1_MODEL_INPUT_SCHEMA,
                    V1_FEATURE_STATE_SCHEMA,
                    V1_OUTPUT_SCHEMA,
                ),
                ModelCapabilities {
                    feature_width: CARD_FEATURES_DIM,
                    supports_curves: true,
                    output_kind: ModelOutputKind::RetrievabilityCurveAndRatingProbabilities,
                },
                optional_sha256(path, &metadata, "checkpoint_sha256")?,
            )
        }

        ModelVersion::V2o => {
            use crate::v2o;
            for (key, value) in [
                ("model_format", v2o::MODEL_FORMAT),
                ("model_input_schema", v2o::INPUT_SCHEMA),
            ] {
                validate_required_metadata(path, &metadata, key, value)?;
            }
            validate_optional_metadata(
                path,
                &metadata,
                "feature_state_schema",
                v2o::FEATURE_STATE_SCHEMA,
            )?;
            validate_optional_metadata(path, &metadata, "output_schema", v2o::OUTPUT_SCHEMA)?;
            let checkpoint_sha256 = optional_sha256(path, &metadata, "checkpoint_sha256")?;
            if checkpoint_sha256.is_none() {
                return Err(artifact_metadata_error(
                    path,
                    "a V2o artifact must name its training checkpoint_sha256",
                ));
            }
            (
                expected_v2o_specs(),
                (
                    v2o::MODEL_FORMAT,
                    v2o::INPUT_SCHEMA,
                    v2o::FEATURE_STATE_SCHEMA,
                    v2o::OUTPUT_SCHEMA,
                ),
                ModelCapabilities {
                    feature_width: v2o::ENCODED_WIDTH,
                    supports_curves: false,
                    output_kind: ModelOutputKind::ImmediatePassProbability,
                },
                checkpoint_sha256,
            )
        }

        ModelVersion::V3o => {
            use crate::v3o;
            for (key, value) in [
                ("model_format", v3o::MODEL_FORMAT),
                ("model_input_schema", v3o::INPUT_SCHEMA),
                ("streams", v3o::STREAMS),
                ("stream_depths", v3o::STREAM_DEPTHS),
                ("stream_schedule", v3o::STREAM_SCHEDULE),
                ("creation_block_rule", v3o::blocks::RULE),
            ] {
                validate_required_metadata(path, &metadata, key, value)?;
            }
            validate_optional_metadata(
                path,
                &metadata,
                "feature_state_schema",
                v3o::FEATURE_STATE_SCHEMA,
            )?;
            validate_optional_metadata(path, &metadata, "output_schema", v3o::OUTPUT_SCHEMA)?;
            // Weights of the earlier V3o model have the same tensors and
            // would run here with plausible, wrong probabilities.
            for (key, expected) in [
                ("memory_update", v3o::MEMORY_UPDATE),
                ("training_block_population", v3o::TRAINING_BLOCK_POPULATION),
            ] {
                let found = metadata.get(key).map(String::as_str);
                if found != Some(expected) {
                    return Err(artifact_metadata_error(
                        path,
                        format!(
                            "a V3o artifact must state {key} = {expected:?}, found {found:?}: \
                             this build runs the V3o model trained with that setting, and \
                             weights trained otherwise (the earlier V3o model) are not \
                             supported"
                        ),
                    ));
                }
            }
            let checkpoint_sha256 = optional_sha256(path, &metadata, "checkpoint_sha256")?;
            if checkpoint_sha256.is_none() {
                return Err(artifact_metadata_error(
                    path,
                    "a V3o artifact must name its training checkpoint_sha256",
                ));
            }
            (
                expected_v3o_specs(),
                (
                    v3o::MODEL_FORMAT,
                    v3o::INPUT_SCHEMA,
                    v3o::FEATURE_STATE_SCHEMA,
                    v3o::OUTPUT_SCHEMA,
                ),
                ModelCapabilities {
                    feature_width: crate::v2o::ENCODED_WIDTH,
                    supports_curves: false,
                    output_kind: ModelOutputKind::ImmediatePassProbability,
                },
                checkpoint_sha256,
            )
        }
    };

    let loaded = safetensors
        .tensors()
        .into_iter()
        .map(|(name, view)| {
            (
                name,
                LoadedTensorMeta {
                    shape: view.shape().to_vec(),
                    dtype: safe_dtype_name(view.dtype()),
                },
            )
        })
        .collect::<BTreeMap<_, _>>();
    let validation = validate_loaded_meta(path, &expected, &loaded);
    if !validation.ok() {
        return Err(WeightLoadError::Validation(Box::new(
            WeightValidationError { report: validation },
        )));
    }
    validate_finite_model_parameters(path, &safetensors)?;

    let source_weights_sha256 = source_weights_sha256(path, &metadata)?;
    let artifact_sha256 = hex_sha256(data);
    let (model_format, model_input_schema, feature_state_schema, output_schema) = identity_fields;
    Ok(ModelArtifactInfo {
        identity: ModelArtifactIdentity {
            model_version,
            model_format: model_format.to_string(),
            model_input_schema: model_input_schema.to_string(),
            feature_state_schema: feature_state_schema.to_string(),
            output_schema: output_schema.to_string(),
            artifact_sha256,
            source_checkpoint_sha256,
            source_weights_sha256,
        },
        capabilities,
        tensor_count: expected.len(),
        parameter_count: parameter_count_from_specs(&expected),
        artifact_size_bytes: data.len() as u64,
    })
}

/// Validate the supported floating-point parameters in the original artifact
/// buffer, before Candle allocates tensors. Call only after schema validation:
/// both supported architectures use FP32 parameters and optional U8 markers.
fn validate_finite_model_parameters(
    path: &Path,
    safetensors: &SafeTensors<'_>,
) -> Result<(), WeightLoadError> {
    for (name, tensor) in safetensors.tensors() {
        if tensor.dtype() == SafeDType::F32
            && tensor
                .data()
                .chunks_exact(4)
                .any(|bytes| !f32::from_le_bytes(bytes.try_into().unwrap()).is_finite())
        {
            return Err(WeightLoadError::NonFiniteTensor {
                path: path.to_path_buf(),
                tensor: name,
            });
        }
    }
    Ok(())
}

fn read_safetensors_metadata(
    path: &Path,
    data: &[u8],
) -> Result<BTreeMap<String, String>, WeightLoadError> {
    let (_, metadata) =
        SafeTensors::read_metadata(data).map_err(|source| WeightLoadError::Parse {
            path: path.to_path_buf(),
            source,
        })?;
    Ok(metadata
        .metadata()
        .as_ref()
        .cloned()
        .unwrap_or_default()
        .into_iter()
        .collect())
}

fn resolve_model_version(
    path: &Path,
    metadata: &BTreeMap<String, String>,
) -> Result<ModelVersion, WeightLoadError> {
    if let Some(value) = metadata.get("canonical_version") {
        if value == REMOVED_V5O_VERSION {
            return Err(artifact_metadata_error(path, V5O_REMOVED_MESSAGE));
        }
        return ModelVersion::parse(value).ok_or_else(|| {
            artifact_metadata_error(path, format!("unknown canonical_version {value:?}"))
        });
    }

    const VERSIONED_MARKERS: &[&str] = &[
        "model_format",
        "model_input_schema",
        "feature_state_schema",
        "output_schema",
        "temporal_schema",
        "objective_format",
        "selected_decay_update",
        "tensor_key_mapping",
    ];
    if let Some(marker) = VERSIONED_MARKERS
        .iter()
        .find(|marker| metadata.contains_key(**marker))
    {
        return Err(artifact_metadata_error(
            path,
            format!(
                "metadata key {marker:?} requires an explicit canonical_version; refusing to infer a model version from partial metadata or tensor dimensions"
            ),
        ));
    }

    Ok(ModelVersion::V1)
}

fn validate_v1_metadata(
    path: &Path,
    metadata: &BTreeMap<String, String>,
) -> Result<(), WeightLoadError> {
    validate_optional_metadata(path, metadata, "model_format", V1_MODEL_FORMAT)?;
    validate_optional_metadata(path, metadata, "model_input_schema", V1_MODEL_INPUT_SCHEMA)?;
    validate_optional_metadata(
        path,
        metadata,
        "feature_state_schema",
        V1_FEATURE_STATE_SCHEMA,
    )?;
    validate_optional_metadata(path, metadata, "output_schema", V1_OUTPUT_SCHEMA)?;
    for incompatible_key in ["temporal_schema", "objective_format"] {
        if metadata.contains_key(incompatible_key) {
            return Err(artifact_metadata_error(
                path,
                format!(
                    "metadata key {incompatible_key:?} is not valid for canonical_version \"v1\""
                ),
            ));
        }
    }
    optional_sha256(path, metadata, "checkpoint_sha256")?;
    source_weights_sha256(path, metadata)?;
    Ok(())
}

fn validate_required_metadata(
    path: &Path,
    metadata: &BTreeMap<String, String>,
    key: &str,
    expected: &str,
) -> Result<(), WeightLoadError> {
    let actual = metadata.get(key).ok_or_else(|| {
        artifact_metadata_error(
            path,
            format!("canonical model artifact is missing required metadata key {key:?}"),
        )
    })?;
    if actual != expected {
        return Err(artifact_metadata_error(
            path,
            format!("metadata {key:?} expected {expected:?}, found {actual:?}"),
        ));
    }
    Ok(())
}

fn validate_optional_metadata(
    path: &Path,
    metadata: &BTreeMap<String, String>,
    key: &str,
    expected: &str,
) -> Result<(), WeightLoadError> {
    if let Some(actual) = metadata.get(key) {
        if actual != expected {
            return Err(artifact_metadata_error(
                path,
                format!("metadata {key:?} expected {expected:?}, found {actual:?}"),
            ));
        }
    }
    Ok(())
}

fn optional_sha256(
    path: &Path,
    metadata: &BTreeMap<String, String>,
    key: &str,
) -> Result<Option<String>, WeightLoadError> {
    metadata
        .get(key)
        .map(|value| {
            validate_sha256(path, key, value)?;
            Ok(value.clone())
        })
        .transpose()
}

fn source_weights_sha256(
    path: &Path,
    metadata: &BTreeMap<String, String>,
) -> Result<Option<String>, WeightLoadError> {
    let legacy = optional_sha256(path, metadata, "source_sha256")?;
    let canonical = optional_sha256(path, metadata, "source_weights_sha256")?;
    if let (Some(legacy), Some(canonical)) = (&legacy, &canonical) {
        if legacy != canonical {
            return Err(artifact_metadata_error(
                path,
                "conflicting source_sha256 and source_weights_sha256 metadata",
            ));
        }
    }
    Ok(canonical.or(legacy))
}

fn validate_sha256(path: &Path, key: &str, value: &str) -> Result<(), WeightLoadError> {
    if value.len() != 64
        || !value
            .bytes()
            .all(|byte| byte.is_ascii_digit() || (b'a'..=b'f').contains(&byte))
    {
        return Err(artifact_metadata_error(
            path,
            format!("metadata {key:?} is not a lowercase 64-character SHA-256 digest"),
        ));
    }
    Ok(())
}

fn hex_sha256(data: &[u8]) -> String {
    Sha256::digest(data)
        .iter()
        .map(|byte| format!("{byte:02x}"))
        .collect()
}

fn artifact_metadata_error(path: &Path, message: impl Into<String>) -> WeightLoadError {
    WeightLoadError::ArtifactMetadata {
        path: path.to_path_buf(),
        message: message.into(),
    }
}

fn add_rwkv_block(
    specs: &mut BTreeMap<String, TensorSpec>,
    module_index: usize,
    layer_index: usize,
    config: ModuleConfig,
) {
    let prefix = format!("rwkv_modules.{module_index}.blocks.{layer_index}");
    let time = format!("{prefix}.time_mixer");
    add_layer_norm(specs, &format!("{time}.layer_norm"), D_MODEL);
    add_param(specs, format!("{time}.rkvdag_lerp"), vec![8, 1, 1, D_MODEL]);
    add_param(
        specs,
        format!("{time}.bonus"),
        vec![1, 1, N_HEADS, HEAD_SIZE],
    );
    add_linear(specs, &format!("{time}.W_r"), D_MODEL, D_MODEL, false);
    add_linear(specs, &format!("{time}.W_k"), D_MODEL, D_MODEL, false);
    add_linear(specs, &format!("{time}.W_v"), D_MODEL, D_MODEL, false);
    add_linear(specs, &format!("{time}.W_o"), D_MODEL, D_MODEL, false);
    add_linear(
        specs,
        &format!("{time}.k_scale_linear"),
        N_HEADS,
        D_MODEL,
        true,
    );
    add_linear(
        specs,
        &format!("{time}.v_scale_linear"),
        N_HEADS,
        D_MODEL,
        true,
    );
    add_lora_simple(specs, &format!("{time}.v_lora_simple"), 8);
    add_lora_simple(specs, &format!("{time}.a_lora_simple"), 16);
    add_lora_simple(specs, &format!("{time}.d_lora_mlp"), 16);
    add_linear(specs, &format!("{time}.lora_A_g"), 16, D_MODEL, false);
    add_linear(specs, &format!("{time}.lora_B_g"), D_MODEL, 16, false);
    add_layer_norm(specs, &format!("{time}.out_group_norm"), D_MODEL);

    let channel = format!("{prefix}.channel_mixer");
    add_layer_norm(specs, &format!("{channel}.layer_norm"), D_MODEL);
    add_param(specs, format!("{channel}.lerp_k"), vec![1, 1, D_MODEL]);
    add_linear(
        specs,
        &format!("{channel}.W_k"),
        config.channel_dim(),
        D_MODEL,
        false,
    );
    add_linear(
        specs,
        &format!("{channel}.W_v"),
        D_MODEL,
        config.channel_dim(),
        false,
    );
}

fn add_lora_simple(specs: &mut BTreeMap<String, TensorSpec>, prefix: &str, d_lora: usize) {
    add_linear(specs, &format!("{prefix}.A"), d_lora, D_MODEL, false);
    add_linear(
        specs,
        &format!("{prefix}.B_and_lamb"),
        D_MODEL,
        d_lora,
        true,
    );
}

fn add_layer_norm(specs: &mut BTreeMap<String, TensorSpec>, prefix: &str, dim: usize) {
    add_param(specs, format!("{prefix}.weight"), vec![dim]);
    add_param(specs, format!("{prefix}.bias"), vec![dim]);
}

fn add_linear(
    specs: &mut BTreeMap<String, TensorSpec>,
    prefix: &str,
    out_dim: usize,
    in_dim: usize,
    bias: bool,
) {
    add_param(specs, format!("{prefix}.weight"), vec![out_dim, in_dim]);
    if bias {
        add_param(specs, format!("{prefix}.bias"), vec![out_dim]);
    }
}

fn add_param(specs: &mut BTreeMap<String, TensorSpec>, name: String, shape: Vec<usize>) {
    let previous = specs.insert(
        name.clone(),
        TensorSpec {
            name,
            shape,
            dtype: DType::F32,
        },
    );
    debug_assert!(previous.is_none());
}

fn validate_loaded_tensors(
    source: &Path,
    expected: &BTreeMap<String, TensorSpec>,
    loaded: &BTreeMap<String, Tensor>,
) -> WeightValidationReport {
    let loaded_meta = loaded
        .iter()
        .map(|(name, tensor)| {
            (
                name.clone(),
                LoadedTensorMeta {
                    shape: tensor.dims().to_vec(),
                    dtype: candle_dtype_name(tensor.dtype()).to_string(),
                },
            )
        })
        .collect::<BTreeMap<_, _>>();
    validate_loaded_meta(source, expected, &loaded_meta)
}

fn validate_loaded_meta(
    source: &Path,
    expected: &BTreeMap<String, TensorSpec>,
    loaded: &BTreeMap<String, LoadedTensorMeta>,
) -> WeightValidationReport {
    let expected_keys = expected.keys().cloned().collect::<BTreeSet<_>>();
    let loaded_keys = loaded.keys().cloned().collect::<BTreeSet<_>>();

    let mut shape_mismatches = Vec::new();
    let mut dtype_mismatches = Vec::new();
    for key in expected_keys.intersection(&loaded_keys) {
        let expected_spec = &expected[key];
        let actual = &loaded[key];
        if actual.shape != expected_spec.shape {
            shape_mismatches.push(ShapeMismatch {
                key: key.clone(),
                expected: expected_spec.shape.clone(),
                actual: actual.shape.clone(),
            });
        }
        let expected_dtype = candle_dtype_name(expected_spec.dtype);
        if actual.dtype != expected_dtype {
            dtype_mismatches.push(DTypeMismatch {
                key: key.clone(),
                expected: expected_dtype.to_string(),
                actual: actual.dtype.clone(),
            });
        }
    }

    WeightValidationReport {
        source: source.to_path_buf(),
        expected_key_count: expected.len(),
        loaded_key_count: loaded.len(),
        missing_keys: expected_keys.difference(&loaded_keys).cloned().collect(),
        unexpected_keys: loaded_keys.difference(&expected_keys).cloned().collect(),
        shape_mismatches,
        dtype_mismatches,
    }
}

fn safe_dtype_name(dtype: SafeDType) -> String {
    match dtype {
        SafeDType::U8 => "U8".to_string(),
        SafeDType::U32 => "U32".to_string(),
        SafeDType::I16 => "I16".to_string(),
        SafeDType::I32 => "I32".to_string(),
        SafeDType::I64 => "I64".to_string(),
        SafeDType::BF16 => "BF16".to_string(),
        SafeDType::F16 => "F16".to_string(),
        SafeDType::F32 => "F32".to_string(),
        SafeDType::F64 => "F64".to_string(),
        other => format!("{other:?}"),
    }
}

fn candle_dtype_name(dtype: DType) -> &'static str {
    match dtype {
        DType::U8 => "U8",
        DType::U32 => "U32",
        DType::I16 => "I16",
        DType::I32 => "I32",
        DType::I64 => "I64",
        DType::BF16 => "BF16",
        DType::F16 => "F16",
        DType::F32 => "F32",
        DType::F64 => "F64",
        DType::F8E4M3 => "F8E4M3",
        DType::F6E2M3 => "F6E2M3",
        DType::F6E3M2 => "F6E3M2",
        DType::F4 => "F4",
        DType::F8E8M0 => "F8E8M0",
    }
}

fn preview(values: &[String], limit: usize) -> String {
    let mut shown = values.iter().take(limit).cloned().collect::<Vec<_>>();
    if values.len() > limit {
        shown.push(format!("... and {} more", values.len() - limit));
    }
    format!("{shown:?}")
}

fn preview_shape_mismatches(values: &[ShapeMismatch], limit: usize) -> String {
    let shown = values
        .iter()
        .take(limit)
        .map(|mismatch| {
            format!(
                "{} expected {:?} actual {:?}",
                mismatch.key, mismatch.expected, mismatch.actual
            )
        })
        .collect::<Vec<_>>();
    append_preview_suffix(shown, values.len(), limit)
}

fn preview_dtype_mismatches(values: &[DTypeMismatch], limit: usize) -> String {
    let shown = values
        .iter()
        .take(limit)
        .map(|mismatch| {
            format!(
                "{} expected {:?} actual {:?}",
                mismatch.key, mismatch.expected, mismatch.actual
            )
        })
        .collect::<Vec<_>>();
    append_preview_suffix(shown, values.len(), limit)
}

fn append_preview_suffix(mut shown: Vec<String>, len: usize, limit: usize) -> String {
    if len > limit {
        shown.push(format!("... and {} more", len - limit));
    }
    format!("{shown:?}")
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashMap;
    use std::time::{SystemTime, UNIX_EPOCH};

    #[test]
    fn stacked_layout_visits_each_stream_stack_in_turn() {
        let visits = STACKED_FIVE_STREAMS.visits();
        let mut expected = Vec::new();
        for (stream, config) in MODULE_CONFIGS.iter().enumerate() {
            for layer in 0..config.n_layers {
                expected.push((stream, layer));
            }
        }
        assert_eq!(visits, expected);
        assert_eq!(visits.len(), 16);
    }

    #[test]
    fn removed_v5o_artifacts_are_refused_by_name() {
        let metadata = BTreeMap::from([("canonical_version".to_owned(), "v5o".to_owned())]);
        let error = resolve_model_version(Path::new("model.safetensors"), &metadata)
            .unwrap_err()
            .to_string();
        assert!(error.contains(V5O_REMOVED_MESSAGE), "{error}");
        assert!(ModelVersion::parse("v5o").is_none());
    }

    /// The model card's table, written out once here and nowhere else:
    /// round r runs layer r of every stream deep enough, in stream order.
    #[test]
    fn round_robin_layout_matches_the_model_card() {
        let [card, deck, note, block, preset, user] = [0, 1, 2, 3, 4, 5];
        assert_eq!(
            ROUND_ROBIN_SIX_STREAMS.visits(),
            vec![
                (card, 0),
                (deck, 0),
                (note, 0),
                (block, 0),
                (preset, 0),
                (user, 0),
                (card, 1),
                (deck, 1),
                (note, 1),
                (block, 1),
                (preset, 1),
                (user, 1),
                (card, 2),
                (deck, 2),
                (preset, 2),
                (user, 2),
                (deck, 3),
                (user, 3),
            ]
        );
    }

    #[test]
    fn v3o_layout_matches_the_artifact_metadata() {
        let layout = ROUND_ROBIN_SIX_STREAMS;
        assert_eq!(layout.kinds.len(), layout.configs.len());
        let streams: Vec<&str> = layout
            .kinds
            .iter()
            .map(|kind| kind.metadata_name())
            .collect();
        assert_eq!(streams.join(","), crate::v3o::STREAMS);
        let depths: Vec<String> = layout
            .configs
            .iter()
            .map(|config| config.n_layers.to_string())
            .collect();
        assert_eq!(depths.join(","), crate::v3o::STREAM_DEPTHS);
        assert_eq!(layout.stream(StreamKind::Block), Some(3));
        assert_eq!(STACKED_FIVE_STREAMS.stream(StreamKind::Block), None);
    }

    #[test]
    fn v3o_schema_matches_the_bundle_contract() {
        let specs = expected_v3o_specs();
        assert_eq!(specs.len(), crate::v3o::TENSOR_COUNT);
        assert_eq!(
            parameter_count_from_specs(&specs),
            crate::v3o::PARAMETER_COUNT
        );
        let v2o = expected_v2o_specs();
        // V3o is V2o's network with one more stream: a block stream shaped
        // like the note stream, between note and preset.
        for (name, spec) in &v2o {
            let moved = name
                .replace("rwkv_modules.4.", "rwkv_modules.5.")
                .replace("rwkv_modules.3.", "rwkv_modules.4.");
            assert_eq!(specs[&moved].shape, spec.shape, "{name}");
        }
        for (name, spec) in &specs {
            if let Some(rest) = name.strip_prefix("rwkv_modules.3.") {
                assert_eq!(
                    spec.shape,
                    specs[&format!("rwkv_modules.2.{rest}")].shape,
                    "{name}"
                );
            }
        }
    }

    #[test]
    fn committed_v3o_artifact_loads_as_v3o() {
        let path = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../tests/fixtures/models/rwkv-p-v3o/model/v3o-acd-sym-w1-9900.safetensors");
        let info = inspect_model_artifact(&path).unwrap();
        assert_eq!(info.identity.model_version, ModelVersion::V3o);
        assert_eq!(info.capabilities.feature_width, crate::v2o::ENCODED_WIDTH);
        assert!(!info.capabilities.supports_curves);
        let loaded = load_any_rwkv_srs_weights(&path).unwrap();
        let weights = crate::model_weights::SrsRwkvRnnWeights::from_loaded_weights(
            loaded.into_loaded_weights(),
        )
        .unwrap();
        assert_eq!(weights.rwkv_modules.len(), 6);
        assert_eq!(weights.visits.len(), 18);
        assert!(weights.curves.is_none());
        // Every time-mixing layer of V3o uses the symmetric erase.
        assert!(weights
            .rwkv_modules
            .iter()
            .flat_map(|stream| &stream.blocks)
            .all(|layer| layer.time_mixer.memory_update == MemoryUpdate::SymmetricErase));
    }

    #[test]
    fn v1_and_v2o_layers_keep_rwkv7_memory_update() {
        assert_eq!(STACKED_FIVE_STREAMS.memory_update, MemoryUpdate::Rwkv7);
        assert_eq!(MemoryUpdate::default(), MemoryUpdate::Rwkv7);
        assert_eq!(
            ROUND_ROBIN_SIX_STREAMS.memory_update,
            MemoryUpdate::SymmetricErase
        );
    }

    #[test]
    fn v3o_artifact_trained_otherwise_is_refused() {
        // The same tensors with another memory update or block population in
        // the metadata: the earlier V3o model's weights look like this.
        let source = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../tests/fixtures/models/rwkv-p-v3o/model/v3o-acd-sym-w1-9900.safetensors");
        for (name, from, to, key) in [
            (
                "v3o-update",
                crate::v3o::MEMORY_UPDATE,
                "rwkv7_published_v1",
                "memory_update",
            ),
            (
                "v3o-population",
                crate::v3o::TRAINING_BLOCK_POPULATION,
                "cards_with_retained_reviews_",
                "training_block_population",
            ),
        ] {
            let altered = TempSafetensors::copied_with_replacement(name, &source, from, to);
            let error = inspect_model_artifact(&altered.path)
                .unwrap_err()
                .to_string();
            assert!(error.contains(key), "{error}");
            assert!(load_any_rwkv_srs_weights(&altered.path).is_err());
        }
    }

    #[test]
    fn expected_schema_matches_python_checkpoint_contract() {
        let specs = expected_weight_specs();
        assert_eq!(specs.len(), 504);
        assert_eq!(
            parameter_count_from_specs(&specs),
            expected_parameter_count()
        );

        assert_eq!(
            specs["features2card.0.weight"].shape,
            vec![FEATURES_FC_DIM, CARD_FEATURES_DIM]
        );
        assert_eq!(
            specs["rwkv_modules.0.blocks.0.time_mixer.rkvdag_lerp"].shape,
            vec![8, 1, 1, D_MODEL]
        );
        assert_eq!(
            specs["rwkv_modules.4.blocks.3.channel_mixer.W_k.weight"].shape,
            vec![256, D_MODEL]
        );
        assert_eq!(specs["p_linear.bias"].shape, vec![4]);
        assert!(specs
            .keys()
            .all(|key| !key.ends_with("lora_B_g.bias") && !key.ends_with("W_k.bias")));
    }

    #[test]
    fn loader_accepts_a_complete_schema_conformant_safetensors_file() {
        let path = TempSafetensors::new("complete");
        write_zero_checkpoint(&path.path);

        let weights = load_rwkv_srs_weights(&path.path).unwrap();

        assert!(weights.validation.ok());
        assert_eq!(weights.tensor_count(), 504);
        assert_eq!(weights.artifact.identity.model_version, ModelVersion::V1);
        assert_eq!(weights.artifact.capabilities.feature_width, 92);
        assert!(weights.artifact.capabilities.supports_curves);
        assert_eq!(
            weights.tensors["features2card.0.weight"].dims(),
            &[FEATURES_FC_DIM, CARD_FEATURES_DIM]
        );
        assert_eq!(
            weights.tensors["features2card.0.weight"].dtype(),
            DType::F32
        );
    }

    #[test]
    fn model_inspection_validation_and_loading_reject_nonfinite_parameters() {
        for value in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
            let path = TempSafetensors::new("nonfinite");
            let mut tensors = zero_checkpoint_tensors();
            tensors.insert(
                "p_linear.bias".to_string(),
                Tensor::from_vec(vec![0.0, 0.0, value, 0.0], 4, &Device::Cpu).unwrap(),
            );
            candle_core::safetensors::save(&tensors, &path.path).unwrap();

            let errors = [
                inspect_model_artifact(&path.path).unwrap_err(),
                validate_safetensors_file(&path.path).unwrap_err(),
                load_rwkv_srs_weights(&path.path).unwrap_err(),
                load_any_rwkv_srs_weights(&path.path).unwrap_err(),
            ];
            for error in errors {
                assert!(matches!(
                    &error,
                    WeightLoadError::NonFiniteTensor { tensor, .. } if tensor == "p_linear.bias"
                ));
                assert!(error.to_string().contains("non-finite"));
            }
        }
    }

    #[test]
    fn finite_parameter_scan_preserves_extreme_values_and_signed_zero() {
        let path = TempSafetensors::new("finite-extremes");
        let mut tensors = zero_checkpoint_tensors();
        let values = [f32::MAX, f32::MIN, f32::from_bits(1), -0.0];
        tensors.insert(
            "p_linear.bias".to_string(),
            Tensor::from_vec(values.to_vec(), 4, &Device::Cpu).unwrap(),
        );
        candle_core::safetensors::save(&tensors, &path.path).unwrap();

        assert!(validate_safetensors_file(&path.path).unwrap().ok());
        inspect_model_artifact(&path.path).unwrap();
        let loaded = load_rwkv_srs_weights(&path.path).unwrap();
        let actual = loaded.tensors["p_linear.bias"].to_vec1::<f32>().unwrap();
        assert_eq!(
            actual
                .iter()
                .map(|value| value.to_bits())
                .collect::<Vec<_>>(),
            values.map(f32::to_bits)
        );
    }

    #[test]
    fn committed_pretrained_checkpoints_load() {
        let repo = repo_root();
        let paths = [
            repo.join("tests/fixtures/models/RWKV_trained_on_101_4999.safetensors"),
            repo.join("tests/fixtures/models/RWKV_trained_on_5000_10000.safetensors"),
        ];

        for path in &paths {
            assert!(
                path.exists(),
                "committed safetensors checkpoint is absent: {}",
                path.display()
            );
        }

        for path in paths {
            let weights = load_rwkv_srs_weights(&path).unwrap();
            assert!(weights.validation.ok(), "{}", path.display());
            assert_eq!(weights.tensor_count(), 504, "{}", path.display());
            assert_eq!(
                weights.tensors["rwkv_modules.4.blocks.3.time_mixer.bonus"].dims(),
                &[1, 1, N_HEADS, HEAD_SIZE],
                "{}",
                path.display()
            );
        }
    }

    #[test]
    fn artifact_inspection_identifies_committed_v1_models_by_complete_schema() {
        let path = repo_root().join("tests/fixtures/models/RWKV_trained_on_101_4999.safetensors");

        let info = inspect_model_artifact(&path).unwrap();

        assert_eq!(info.identity.model_version, ModelVersion::V1);
        assert_eq!(info.identity.model_format, V1_MODEL_FORMAT);
        assert_eq!(info.identity.model_input_schema, V1_MODEL_INPUT_SCHEMA);
        assert_eq!(info.identity.feature_state_schema, V1_FEATURE_STATE_SCHEMA);
        assert_eq!(info.identity.output_schema, V1_OUTPUT_SCHEMA);
        assert_eq!(
            info.identity.artifact_sha256,
            "fa35cd87ee3589ad7457d54f844c90cb94d19d56e5104df04aa5fb0dcf28c4e9"
        );
        assert_eq!(
            info.identity.source_weights_sha256.as_deref(),
            Some("82d60a4de2e26b4064b86359874e458d1546c0e9651c5dbdf9b8f449a9b97114")
        );
        assert_eq!(info.identity.source_checkpoint_sha256, None);
        assert_eq!(info.tensor_count, 504);
        assert_eq!(info.parameter_count, EXPECTED_PARAMETER_COUNT);
        assert_eq!(info.capabilities.feature_width, CARD_FEATURES_DIM);
        assert!(info.capabilities.supports_curves);
        assert_eq!(
            info.capabilities.output_kind,
            ModelOutputKind::RetrievabilityCurveAndRatingProbabilities
        );
        assert_eq!(
            info.artifact_size_bytes,
            std::fs::metadata(path).unwrap().len()
        );
    }

    #[test]
    fn validation_reports_missing_unexpected_shape_and_dtype_errors() {
        let path = TempSafetensors::new("bad");
        let mut tensors = HashMap::new();
        tensors.insert(
            "features2card.0.weight".to_string(),
            Tensor::zeros((1usize, CARD_FEATURES_DIM), DType::F64, &Device::Cpu).unwrap(),
        );
        tensors.insert(
            "unexpected.weight".to_string(),
            Tensor::zeros((2usize, 2usize), DType::F32, &Device::Cpu).unwrap(),
        );
        candle_core::safetensors::save(&tensors, &path.path).unwrap();

        let report = validate_safetensors_file(&path.path).unwrap();

        assert!(!report.ok());
        assert_eq!(report.expected_key_count, 504);
        assert_eq!(report.loaded_key_count, 2);
        assert!(report
            .missing_keys
            .contains(&"features2card.0.bias".to_string()));
        assert_eq!(report.unexpected_keys, vec!["unexpected.weight"]);
        assert_eq!(
            report.shape_mismatches,
            vec![ShapeMismatch {
                key: "features2card.0.weight".to_string(),
                expected: vec![FEATURES_FC_DIM, CARD_FEATURES_DIM],
                actual: vec![1, CARD_FEATURES_DIM],
            }]
        );
        assert_eq!(
            report.dtype_mismatches,
            vec![DTypeMismatch {
                key: "features2card.0.weight".to_string(),
                expected: "F32".to_string(),
                actual: "F64".to_string(),
            }]
        );
    }

    #[test]
    fn loader_fails_fast_with_validation_error_before_returning_tensors() {
        let path = TempSafetensors::new("invalid");
        let tensors = HashMap::from([(
            "features2card.0.weight".to_string(),
            Tensor::zeros((1usize, CARD_FEATURES_DIM), DType::F32, &Device::Cpu).unwrap(),
        )]);
        candle_core::safetensors::save(&tensors, &path.path).unwrap();

        let err = load_rwkv_srs_weights(&path.path).unwrap_err();

        match err {
            WeightLoadError::Validation(err) => {
                assert!(!err.report.ok());
                assert_eq!(err.report.loaded_key_count, 1);
                assert!(!err.report.missing_keys.is_empty());
                assert!(!err.to_string().is_empty());
            }
            other => panic!("expected validation error, got {other:?}"),
        }
    }

    fn write_zero_checkpoint(path: &Path) {
        candle_core::safetensors::save(&zero_checkpoint_tensors(), path).unwrap();
    }

    fn zero_checkpoint_tensors() -> HashMap<String, Tensor> {
        expected_weight_specs()
            .into_iter()
            .map(|(name, spec)| {
                let tensor = Tensor::zeros(spec.shape.as_slice(), DType::F32, &Device::Cpu)
                    .unwrap_or_else(|err| panic!("failed to create tensor {name}: {err}"));
                (name, tensor)
            })
            .collect()
    }

    fn repo_root() -> PathBuf {
        Path::new(env!("CARGO_MANIFEST_DIR"))
            .parent()
            .and_then(Path::parent)
            .expect("crate lives under rust/rwkv-srs-cpu")
            .to_path_buf()
    }

    struct TempSafetensors {
        path: PathBuf,
    }

    impl TempSafetensors {
        fn new(name: &str) -> Self {
            let nanos = SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .expect("system clock is before unix epoch")
                .as_nanos();
            let path = std::env::temp_dir().join(format!(
                "rwkv_srs_rs_{name}_{}_{}.safetensors",
                std::process::id(),
                nanos
            ));
            Self { path }
        }

        fn copied_with_replacement(name: &str, source: &Path, from: &str, to: &str) -> Self {
            assert_eq!(from.len(), to.len(), "in-place replacement must keep size");
            let temp = Self::new(name);
            let mut bytes = std::fs::read(source).unwrap();
            let from = from.as_bytes();
            let matches = bytes
                .windows(from.len())
                .enumerate()
                .filter_map(|(index, value)| (value == from).then_some(index))
                .collect::<Vec<_>>();
            assert!(!matches.is_empty(), "replacement source was not present");
            for index in matches.into_iter().rev() {
                bytes[index..index + from.len()].copy_from_slice(to.as_bytes());
            }
            std::fs::write(&temp.path, bytes).unwrap();
            temp
        }
    }

    impl Drop for TempSafetensors {
        fn drop(&mut self) {
            let _ = std::fs::remove_file(&self.path);
        }
    }
}
