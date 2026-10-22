//! V5o's interleaved schedule over the shared readable RWKV7 layer equations.

use anyhow::{bail, Result};
use candle_core::{DType, Device, Tensor};
use candle_nn::ops;

use crate::binary_model::recurrent::{layer_forward, layer_norm, layer_predict_batch, linear};
use crate::binary_model::BinaryModuleState;

use super::weights::{V5oWeights, INPUT_WIDTH};

fn with_oracle_inputs<T>(f: impl FnOnce() -> candle_core::Result<T>) -> candle_core::Result<T> {
    crate::cpu_config::with_oracle_cpu_config(|| {
        // Reuse the qualified binary model view-based inputs without changing the
        // readable equations or V5o's interleaved per-stream carry schedule.
        crate::binary_model::recurrent::with_borrowed_recurrence_inputs(f)
    })
}

pub(crate) const STREAMS: usize = 5;
pub(crate) const DEPTHS: [usize; STREAMS] = [3, 4, 2, 3, 4];
pub(crate) type ModuleState = BinaryModuleState;

fn batch_centered_norm_enabled() -> bool {
    // Retain an internal same-build control for the allocation optimization.
    // Both arms preserve Candle's centered arithmetic and reduction order.
    !std::env::var("RWKV_SRS_V5O_ORACLE_BATCH_CENTERED_NORM").is_ok_and(|value| {
        matches!(
            value.trim().to_ascii_lowercase().as_str(),
            "0" | "false" | "no"
        )
    })
}

pub(crate) struct OracleEvaluation {
    pub(crate) base_logit: f32,
    pub(crate) next_states: [ModuleState; STREAMS],
}

#[derive(Debug)]
pub(crate) struct V5oOracle {
    pub(crate) weights: V5oWeights,
}

impl V5oOracle {
    pub(crate) fn from_loaded_weights(
        loaded: crate::weights::ValidatedLoadedWeights,
    ) -> Result<Self> {
        Ok(Self {
            weights: V5oWeights::from_loaded_weights(loaded)?,
        })
    }

    pub(crate) fn load(path: &std::path::Path) -> Result<Self> {
        Ok(Self {
            weights: V5oWeights::load(path)?,
        })
    }

    fn project(&self, features: &Tensor) -> candle_core::Result<Tensor> {
        let weights = &self.weights.backbone.features2card;
        let x = ops::silu(&linear(features, &weights.input_linear)?)?;
        ops::silu(&linear(
            &layer_norm(&x, &weights.norm)?,
            &weights.output_linear,
        )?)
    }

    fn head(&self, hidden: &Tensor) -> candle_core::Result<Vec<f32>> {
        let weights = &self.weights.backbone;
        let hidden = layer_norm(hidden, &weights.prehead_norm)?;
        linear(
            &linear(&hidden, &weights.head_p)?.relu()?,
            &weights.pass_linear,
        )?
        .flatten_all()?
        .to_vec1::<f32>()
    }

    pub(crate) fn evaluate(
        &self,
        features: &[f32],
        states: [Option<&ModuleState>; STREAMS],
    ) -> Result<OracleEvaluation> {
        validate_features(features)?;
        for (stream, state) in states.iter().enumerate() {
            if let Some(state) = state {
                state.validate(DEPTHS[stream])?;
            }
        }
        with_oracle_inputs(|| self.evaluate_inner::<true>(features, states)).map_err(Into::into)
    }

    // Production uses the mature shared state-producing layer. Unit tests
    // retain the readable primitive as a control without duplicating V5o's
    // interleaved scheduler or exposing another runtime execution mode.
    fn evaluate_inner<const SHARED_LAYER: bool>(
        &self,
        features: &[f32],
        states: [Option<&ModuleState>; STREAMS],
    ) -> candle_core::Result<OracleEvaluation> {
        let features = Tensor::from_slice(features, (1, INPUT_WIDTH), &Device::Cpu)?;
        let mut hidden = self.project(&features)?;
        let zero = Tensor::zeros((1, 128), DType::F32, &Device::Cpu)?;
        let zero = if SHARED_LAYER {
            zero
        } else {
            zero.unsqueeze(1)?
        };
        let mut v0: [Tensor; STREAMS] = std::array::from_fn(|_| zero.clone());
        let mut next: [ModuleState; STREAMS] = std::array::from_fn(|stream| ModuleState {
            time_shift_by_layer: Vec::with_capacity(DEPTHS[stream]),
            wkv_by_layer: Vec::with_capacity(DEPTHS[stream]),
            channel_shift_by_layer: Vec::with_capacity(DEPTHS[stream]),
        });
        for layer in 0..4 {
            for stream in 0..STREAMS {
                let Some(block) = self.weights.backbone.rwkv_modules[stream].blocks.get(layer)
                else {
                    continue;
                };
                let time =
                    states[stream].map(|s| (&s.time_shift_by_layer[layer], &s.wkv_by_layer[layer]));
                let channel = states[stream].map(|s| &s.channel_shift_by_layer[layer]);
                let (output, carry, time_shift, wkv, channel_shift) = if SHARED_LAYER {
                    crate::model::rwkv_layer_forward(block, &hidden, &v0[stream], time, channel)?
                } else {
                    let row = layer_forward(block, &hidden, &v0[stream], time, channel)?;
                    (
                        row.hidden,
                        row.v0,
                        row.time_shift,
                        row.wkv,
                        row.channel_shift,
                    )
                };
                hidden = output;
                v0[stream] = carry;
                next[stream].time_shift_by_layer.push(time_shift);
                next[stream].wkv_by_layer.push(wkv);
                next[stream].channel_shift_by_layer.push(channel_shift);
            }
        }
        let base_logit = self.head(&hidden)?[0];
        if !base_logit.is_finite() {
            candle_core::bail!("V5o Oracle produced a non-finite logit");
        }
        Ok(OracleEvaluation {
            base_logit,
            next_states: next,
        })
    }

    pub(crate) fn predict_batch(
        &self,
        features: &[Vec<f32>],
        states: &[[Option<&ModuleState>; STREAMS]],
    ) -> Result<Vec<f32>> {
        self.predict_batch_with_normalization(features, states, batch_centered_norm_enabled())
    }

    fn predict_batch_with_normalization(
        &self,
        features: &[Vec<f32>],
        states: &[[Option<&ModuleState>; STREAMS]],
        centered_norm: bool,
    ) -> Result<Vec<f32>> {
        if features.len() != states.len() {
            bail!("V5o query/state row counts differ");
        }
        if features.is_empty() {
            return Ok(Vec::new());
        }
        for (features, state) in features.iter().zip(states) {
            validate_features(features)?;
            for (stream, state) in state.iter().enumerate() {
                if let Some(state) = state {
                    state.validate(DEPTHS[stream])?;
                }
            }
        }
        with_oracle_inputs(|| {
            if features.len() == 1 {
                self.predict_scalar_shared_inner(&features[0], states[0])
            } else {
                // The observational recurrence can read canonical WKV rows
                // directly; packing duplicates them without changing math.
                crate::ops::with_centered_layer_norm(centered_norm, || {
                    self.predict_batch_inner::<true>(features, states)
                })
            }
        })
        .map_err(Into::into)
    }

    fn predict_scalar_shared_inner(
        &self,
        features: &[f32],
        states: [Option<&ModuleState>; STREAMS],
    ) -> candle_core::Result<Vec<f32>> {
        let input = Tensor::from_slice(features, (1, INPUT_WIDTH), &Device::Cpu)?;
        let mut hidden = self.project(&input)?;
        // The shared layer carries [B,C], unlike the readable batch [B,1,C].
        // Each stream keeps its own first-layer v0 across interleaved rounds.
        let zero = Tensor::zeros((1, 128), DType::F32, &Device::Cpu)?;
        let mut v0: [Tensor; STREAMS] = std::array::from_fn(|_| zero.clone());
        for layer in 0..4 {
            for stream in 0..STREAMS {
                let Some(block) = self.weights.backbone.rwkv_modules[stream].blocks.get(layer)
                else {
                    continue;
                };
                let time =
                    states[stream].map(|s| (&s.time_shift_by_layer[layer], &s.wkv_by_layer[layer]));
                let channel = states[stream].map(|s| &s.channel_shift_by_layer[layer]);
                (hidden, v0[stream]) = crate::model::rwkv_layer_predict_forward_oracle(
                    block,
                    &hidden,
                    &v0[stream],
                    time,
                    channel,
                )?;
            }
        }
        let logits = self.head(&hidden)?;
        if logits.iter().any(|x| !x.is_finite()) {
            candle_core::bail!("V5o Oracle produced non-finite logits");
        }
        Ok(logits)
    }

    fn predict_batch_inner<const BORROW_STATE_ROWS: bool>(
        &self,
        features: &[Vec<f32>],
        states: &[[Option<&ModuleState>; STREAMS]],
    ) -> candle_core::Result<Vec<f32>> {
        let flat: Vec<f32> = features.iter().flatten().copied().collect();
        let input = Tensor::from_slice(&flat, (features.len(), INPUT_WIDTH), &Device::Cpu)?;
        let mut hidden = self.project(&input)?;
        let zero = Tensor::zeros((features.len(), 1, 128), DType::F32, &Device::Cpu)?;
        let mut v0: [Tensor; STREAMS] = std::array::from_fn(|_| zero.clone());
        for layer in 0..4 {
            for stream in 0..STREAMS {
                let Some(block) = self.weights.backbone.rwkv_modules[stream].blocks.get(layer)
                else {
                    continue;
                };
                let state: Vec<_> = states.iter().map(|s| s[stream]).collect();
                (hidden, v0[stream]) = layer_predict_batch::<BORROW_STATE_ROWS>(
                    block,
                    &hidden,
                    &v0[stream],
                    &state,
                    layer,
                )?;
            }
        }
        let logits = self.head(&hidden)?;
        if logits.iter().any(|x| !x.is_finite()) {
            candle_core::bail!("V5o Oracle produced non-finite logits");
        }
        Ok(logits)
    }
}

fn validate_features(features: &[f32]) -> Result<()> {
    if features.len() != INPUT_WIDTH || features.iter().any(|x| !x.is_finite()) {
        bail!("V5o expects {INPUT_WIDTH} finite encoded values");
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cpu_config::with_oracle_cpu_config;

    fn patterned_model() -> V5oOracle {
        let mut tensors = std::collections::BTreeMap::new();
        for (name, spec) in super::super::weights::expected_specs() {
            if spec.dtype != DType::F32 || name.starts_with("compact_") {
                continue;
            }
            let seed = name.bytes().map(usize::from).sum::<usize>();
            let normalization = name.ends_with(".weight")
                && (name.contains("norm") || name == "features2card.2.weight");
            let values = (0..spec.shape.iter().product::<usize>())
                .map(|i| {
                    let pattern = ((i * 7 + seed) % 17) as f32 - 8.0;
                    if normalization {
                        1.0 + pattern * 0.001
                    } else {
                        pattern * 0.0005
                    }
                })
                .collect::<Vec<_>>();
            tensors.insert(
                name,
                Tensor::from_vec(values, spec.shape.as_slice(), &Device::Cpu).unwrap(),
            );
        }
        let mut weights = super::super::weights::fabricated_weights();
        weights.backbone =
            crate::model_weights::BinaryBackboneWeights::from_tensor_map(tensors).unwrap();
        V5oOracle { weights }
    }

    fn state_bits(states: &[ModuleState; STREAMS]) -> Vec<Vec<u32>> {
        states
            .iter()
            .flat_map(|s| {
                s.time_shift_by_layer
                    .iter()
                    .chain(&s.wkv_by_layer)
                    .chain(&s.channel_shift_by_layer)
            })
            .map(|tensor| {
                tensor
                    .flatten_all()
                    .unwrap()
                    .to_vec1::<f32>()
                    .unwrap()
                    .into_iter()
                    .map(f32::to_bits)
                    .collect()
            })
            .collect()
    }

    #[test]
    fn borrowed_inputs_preserve_interleaved_states_and_observational_logits() {
        fn input_states(
            states: &Option<[ModuleState; STREAMS]>,
            event: usize,
        ) -> [Option<&ModuleState>; STREAMS] {
            std::array::from_fn(|stream| {
                if (event + stream) % 7 == 0 {
                    None
                } else {
                    states.as_ref().map(|s| &s[stream])
                }
            })
        }
        let model = patterned_model();
        let mut copied: Option<[ModuleState; STREAMS]> = None;
        let mut borrowed: Option<[ModuleState; STREAMS]> = None;
        for event in 0..6 {
            let features: Vec<_> = (0..INPUT_WIDTH)
                .map(|i| ((i + 3 * event) % 23) as f32 / 11.0 - 1.0)
                .collect();
            // Call the same readable schedule without the view guard for an
            // allocation-heavy control, entirely inside this test module.
            let control = with_oracle_cpu_config(|| {
                model.evaluate_inner::<false>(&features, input_states(&copied, event))
            })
            .unwrap();
            let candidate = with_oracle_inputs(|| {
                model.evaluate_inner::<false>(&features, input_states(&borrowed, event))
            })
            .unwrap();
            assert_eq!(control.base_logit.to_bits(), candidate.base_logit.to_bits());
            let before = state_bits(&control.next_states);
            assert_eq!(before, state_bits(&candidate.next_states));
            assert!(before.iter().flatten().any(|&v| v & 0x7fff_ffff != 0));

            for count in [1, 3, 8] {
                let queries: Vec<_> = (0..count)
                    .map(|row| features.iter().map(|&x| x + row as f32 * 0.01).collect())
                    .collect();
                let control_states =
                    vec![std::array::from_fn(|s| Some(&control.next_states[s])); count];
                let candidate_states =
                    vec![std::array::from_fn(|s| Some(&candidate.next_states[s])); count];
                let expected = with_oracle_cpu_config(|| {
                    model.predict_batch_inner::<false>(&queries, &control_states)
                })
                .unwrap();
                let actual = with_oracle_inputs(|| {
                    model.predict_batch_inner::<false>(&queries, &candidate_states)
                })
                .unwrap();
                assert_eq!(
                    expected.into_iter().map(f32::to_bits).collect::<Vec<_>>(),
                    actual.into_iter().map(f32::to_bits).collect::<Vec<_>>()
                );
            }
            assert_eq!(before, state_bits(&control.next_states));
            assert_eq!(before, state_bits(&candidate.next_states));
            copied = Some(control.next_states);
            borrowed = Some(candidate.next_states);
        }
    }

    #[test]
    fn borrowed_state_rows_preserve_interleaved_query_logits_exactly() {
        let model = patterned_model();
        let features_for = |seed: usize| {
            (0..INPUT_WIDTH)
                .map(|i| ((i * 5 + seed * 3) % 37) as f32 / 17.0 - 1.0)
                .collect::<Vec<_>>()
        };
        let mut resident: Vec<_> = (0..3)
            .map(|seed| {
                model
                    .evaluate(&features_for(seed), [None; STREAMS])
                    .unwrap()
                    .next_states
            })
            .collect();
        // Same logical shape but non-contiguous storage exercises the owned
        // logical-order fallback independently of the usual canonical views.
        for state in resident[2].iter_mut() {
            for wkv in &mut state.wkv_by_layer {
                *wkv = wkv.transpose(3, 4).unwrap();
                assert!(wkv.layout().contiguous_offsets().is_none());
            }
        }
        let before: Vec<_> = resident.iter().map(state_bits).collect();
        for count in [1, 3, 8] {
            let features: Vec<_> = (0..count).map(|i| features_for(i + 11)).collect();
            for case in 0..4 {
                let states: Vec<_> = (0..count)
                    .map(|row| {
                        std::array::from_fn(|stream| match case {
                            0 => None,
                            1 => Some(&resident[0][stream]),
                            2 => Some(&resident[(row + stream) % resident.len()][stream]),
                            _ if (row + stream) % 3 == 0 => None,
                            _ => Some(&resident[(row + stream) % resident.len()][stream]),
                        })
                    })
                    .collect();
                let expected = with_oracle_inputs(|| {
                    crate::ops::with_centered_layer_norm(batch_centered_norm_enabled(), || {
                        model.predict_batch_inner::<false>(&features, &states)
                    })
                })
                .unwrap();
                let actual = with_oracle_inputs(|| {
                    crate::ops::with_centered_layer_norm(batch_centered_norm_enabled(), || {
                        model.predict_batch_inner::<true>(&features, &states)
                    })
                })
                .unwrap();
                assert_eq!(
                    expected.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                    actual.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                    "count={count}, case={case}"
                );
                if count > 1 {
                    let production = model.predict_batch(&features, &states).unwrap();
                    assert_eq!(
                        actual.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                        production.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                        "production count={count}, case={case}"
                    );
                }
            }
        }
        assert_eq!(before, resident.iter().map(state_bits).collect::<Vec<_>>());
    }

    #[test]
    fn centered_batch_norm_is_observational_and_keeps_scalar_answers_exact() {
        let model = patterned_model();
        let features_for = |seed: usize| {
            (0..INPUT_WIDTH)
                .map(|i| ((i * 7 + seed * 11) % 43) as f32 / 19.0 - 1.0)
                .collect::<Vec<_>>()
        };
        let resident = model
            .evaluate(&features_for(0), [None; STREAMS])
            .unwrap()
            .next_states;
        let before = state_bits(&resident);
        let refs = std::array::from_fn(|stream| Some(&resident[stream]));
        let scalar = model
            .predict_batch_with_normalization(&[features_for(1)], &[refs], false)
            .unwrap();
        let answer = model.evaluate(&features_for(2), refs).unwrap();
        for count in [1, 3, 8, 96] {
            let features: Vec<_> = (0..count).map(|row| features_for(row + 1)).collect();
            let states = vec![refs; count];
            let expected = model
                .predict_batch_with_normalization(&features, &states, false)
                .unwrap();
            let actual = model
                .predict_batch_with_normalization(&features, &states, true)
                .unwrap();
            for (a, b) in actual.iter().zip(&expected) {
                assert!(a.is_finite() && b.is_finite());
                assert_eq!(a.to_bits(), b.to_bits(), "count={count}: {a} vs {b}");
            }
            assert_eq!(before, state_bits(&resident));
            let after_scalar = model
                .predict_batch_with_normalization(&[features_for(1)], &[refs], true)
                .unwrap();
            assert_eq!(
                scalar.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                after_scalar.iter().map(|v| v.to_bits()).collect::<Vec<_>>()
            );
            let after_answer = model.evaluate(&features_for(2), refs).unwrap();
            assert_eq!(
                answer.base_logit.to_bits(),
                after_answer.base_logit.to_bits()
            );
            assert_eq!(
                state_bits(&answer.next_states),
                state_bits(&after_answer.next_states)
            );
        }
    }

    #[test]
    fn shared_answer_layers_preserve_interleaved_recurrence_and_input_state() {
        fn inputs(
            states: &Option<[ModuleState; STREAMS]>,
            event: usize,
        ) -> [Option<&ModuleState>; STREAMS] {
            std::array::from_fn(|stream| {
                if (event + stream) % 7 == 0 {
                    None
                } else {
                    states.as_ref().map(|s| &s[stream])
                }
            })
        }
        let model = patterned_model();
        let mut control: Option<[ModuleState; STREAMS]> = None;
        let mut candidate: Option<[ModuleState; STREAMS]> = None;
        for event in 0..24 {
            let features: Vec<_> = (0..INPUT_WIDTH)
                .map(|i| ((i * 3 + event * 7) % 29) as f32 / 13.0 - 1.0)
                .collect();
            let before_control = control.as_ref().map(state_bits);
            let before_candidate = candidate.as_ref().map(state_bits);
            let expected = with_oracle_inputs(|| {
                model.evaluate_inner::<false>(&features, inputs(&control, event))
            })
            .unwrap();
            let actual = with_oracle_inputs(|| {
                model.evaluate_inner::<true>(&features, inputs(&candidate, event))
            })
            .unwrap();
            assert!((actual.base_logit - expected.base_logit).abs() <= 1e-5);
            let sigmoid = |x: f32| 1.0 / (1.0 + (-x).exp());
            assert!((sigmoid(actual.base_logit) - sigmoid(expected.base_logit)).abs() <= 2e-6);
            for (a, b) in state_bits(&actual.next_states)
                .iter()
                .zip(state_bits(&expected.next_states))
            {
                assert_eq!(a.len(), b.len());
                for (&a, b) in a.iter().zip(b) {
                    let (a, b) = (f32::from_bits(a), f32::from_bits(b));
                    assert!(a.is_finite() && b.is_finite());
                    assert!((a - b).abs() <= 1e-5, "event {event}: state {a} vs {b}");
                }
            }
            assert_eq!(before_control, control.as_ref().map(state_bits));
            assert_eq!(before_candidate, candidate.as_ref().map(state_bits));
            control = Some(expected.next_states);
            candidate = Some(actual.next_states);
        }
    }

    #[test]
    fn shared_scalar_layers_preserve_interleaved_carry_and_observational_state() {
        let model = patterned_model();
        let mut states: Option<[ModuleState; STREAMS]> = None;
        for event in 0..12 {
            let features: Vec<_> = (0..INPUT_WIDTH)
                .map(|i| ((i * 3 + event * 7) % 29) as f32 / 13.0 - 1.0)
                .collect();
            let before = states.as_ref().map(state_bits);
            let refs = std::array::from_fn(|stream| {
                if (event + stream) % 7 == 0 {
                    None
                } else {
                    states.as_ref().map(|s| &s[stream])
                }
            });
            let expected = with_oracle_inputs(|| {
                model.predict_batch_inner::<false>(&[features.clone()], &[refs])
            })
            .unwrap()[0];
            let actual = with_oracle_inputs(|| model.predict_scalar_shared_inner(&features, refs))
                .unwrap()[0];
            assert!(
                (actual - expected).abs() <= 1e-5,
                "event {event}: {actual} vs {expected}"
            );
            let sigmoid = |x: f32| 1.0 / (1.0 + (-x).exp());
            assert!((sigmoid(actual) - sigmoid(expected)).abs() <= 2e-6);
            assert_eq!(before, states.as_ref().map(state_bits));
            let advanced = model.evaluate(&features, refs).unwrap();
            states = Some(advanced.next_states);
        }
    }
}
