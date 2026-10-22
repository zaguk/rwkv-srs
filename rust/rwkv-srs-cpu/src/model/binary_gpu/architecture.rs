//! Model-specific scheduling around the shared binary RWKV7 GPU equations.

use super::*;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(super) enum BinaryGpuArchitecture {
    V5o,
}

impl BinaryGpuArchitecture {
    pub(super) fn name(self) -> &'static str {
        match self {
            Self::V5o => "v5o",
        }
    }

    pub(super) fn feature_width(self) -> usize {
        match self {
            Self::V5o => crate::v5o::weights::INPUT_WIDTH,
        }
    }

    pub(super) fn v0_streams(self) -> usize {
        5
    }

    pub(super) fn layer_schedule(self, depths: [usize; 5]) -> Vec<(usize, usize)> {
        match self {
            Self::V5o => (0..depths.into_iter().max().unwrap_or(0))
                .flat_map(|layer| {
                    (0..5).filter_map(move |stream| {
                        (layer < depths[stream]).then_some((stream, layer))
                    })
                })
                .collect(),
        }
    }

    pub(super) fn validate_outputs(self, values: &[f32]) -> Result<()> {
        ensure!(
            values.iter().all(|value| value.is_finite()),
            "{} GPU produced an invalid base logit",
            self.name(),
        );
        Ok(())
    }

    /// V5o must return to the
    /// shared hidden rows after each layer so the next stream sees that round.
    pub(super) fn scan_layer_schedule(
        self,
        depths: [usize; 5],
    ) -> Vec<(usize, std::ops::Range<usize>)> {
        match self {
            Self::V5o => self
                .layer_schedule(depths)
                .into_iter()
                .map(|(stream, layer)| (stream, layer..layer + 1))
                .collect(),
        }
    }

    /// Adapt the shared shader template for V5o feature transport,
    /// block order/carry ownership, and the head's base-logit output contract.
    pub(super) fn adapt_shader(
        self,
        source: String,
        private_carry: bool,
        reuse_feature_scratch: bool,
    ) -> Result<String> {
        let mut source = source;
        fn replace(source: &mut String, old: &str, new: &str, count: usize) -> Result<()> {
            ensure!(
                source.matches(old).count() == count,
                "shared binary GPU shader template changed: expected {count} matches for {old:?}"
            );
            *source = source.replace(old, new);
            Ok(())
        }
        let width = self.feature_width();
        let padded = width.div_ceil(4) * 4;
        let x_width = if reuse_feature_scratch { 128 } else { padded };
        let feature_buffer = if reuse_feature_scratch { "tmp1" } else { "x" };
        let carry = if private_carry {
            "var<private> stream_v0: array<f32, 5>;"
        } else {
            "var<workgroup> stream_v0: array<f32, 640>;"
        };
        replace(
            &mut source,
            "var<workgroup> x: array<f32, /*__PREDICTION_SMALL_VALUES__*/>;",
            &format!("var<workgroup> x: array<f32, {x_width}>;\n{carry}"),
            1,
        )?;
        let load = "    if (lane < /*__FEATURE_DIM__*/u) {\n        x[lane] = feature_rows[row * /*__FEATURE_DIM__*/u + lane];\n    }";
        let wide_load = format!("    var feature_index = lane;\n    loop {{\n        if (feature_index >= {padded}u) {{ break; }}\n        {feature_buffer}[feature_index] = 0.0;\n        if (feature_index < {width}u) {{\n            {feature_buffer}[feature_index] = feature_rows[row * {width}u + feature_index];\n        }}\n        feature_index += 128u;\n    }}");
        replace(&mut source, load, &wide_load, 2)?;
        if reuse_feature_scratch {
            // Both entry points write the first projection to tmp0 and finish
            // its workgroup barrier before normalization overwrites tmp1.
            // Later recurrent layers only need the 128-value embedding in x.
            replace(
                &mut source,
                "linear_x(BUF_TMP0, /*__FEATURE_DIM__*/u, 512u",
                "linear_tmp1(BUF_TMP0, /*__FEATURE_DIM__*/u, 512u",
                1,
            )?;
            replace(
                &mut source,
                "prediction_linear_x(BUF_TMP0_SILU, /*__FEATURE_DIM__*/u, 512u",
                "prediction_linear_tmp1(BUF_TMP0_SILU, /*__FEATURE_DIM__*/u, 512u",
                1,
            )?;
        }
        replace(
            &mut source,
            "/*__FEATURE_DIM__*/u, 512u",
            &format!("{padded}u, 512u"),
            2,
        )?;
        // Separate storage carries preserve each stream's first block across
        // intervening streams in the processing schedule.
        replace(
            &mut source,
            "v0_rows[row * CHANNELS + lane]",
            "v0_rows[(params.module_index * params.row_count + row) * CHANNELS + lane]",
            2,
        )?;
        replace(
            &mut source,
            "extra[V0_OFFSET + lane]",
            if private_carry {
                // No lane reads another lane's carry channel.
                "stream_v0[module_index]"
            } else {
                "stream_v0[module_index * CHANNELS + lane]"
            },
            2,
        )?;

        let start = source
            .find("    var local_layer = 0u;\n")
            .context("shared prediction schedule start missing")?;
        let end = source[start..]
            .find("\n    layer_norm(BUF_X, BUF_NORM, CHANNELS, /*__PREHEAD_W__*/")
            .map(|relative| start + relative)
            .context("shared prediction schedule end missing")?;
        let depths = [3, 4, 2, 3, 4];
        let offsets = [0, 3, 7, 9, 12];
        let mut schedule = String::new();
        // Keep the shader compact: one dynamic four-round loop rather than
        // sixteen inlined copies of every recurrent projection.
        schedule.push_str("    var round = 0u;\n    loop {\n        if (round >= 4u) { break; }\n");
        for stream in 0..5 {
            schedule.push_str(&format!(
                "        if (round < {}u) {{\n            run_observational_layer({stream}u, {}u + round, round, {}u, prediction_state_slots[row * 5u + {stream}u], lane);\n        }}\n",
                depths[stream], offsets[stream], depths[stream],
            ));
        }
        schedule.push_str("        round += 1u;\n    }\n");
        source.replace_range(start..end, &schedule);
        replace(&mut source, "sigmoid(tmp1[0])", "tmp1[0]", 2)?;
        Ok(source)
    }

    /// Pair two observational V5o queries without changing recurrent precision
    /// or the model's interleaved schedule. Carries are channel-local private
    /// values: each invocation owns one channel of both rows for all streams.
    pub(super) fn adapt_shared_prediction(self, mut source: String) -> Result<String> {
        fn replace(source: &mut String, old: &str, new: &str, count: usize) -> Result<()> {
            ensure!(
                source.matches(old).count() == count,
                "shared-row template changed: expected {count} matches for {old:?}"
            );
            *source = source.replace(old, new);
            Ok(())
        }
        let old_load = format!(
            r#"        if (index >= {TEMPLATE_FEATURE_WIDTH}u) {{ break; }}
        x[index] = f32(feature_rows[row0 * {TEMPLATE_FEATURE_WIDTH}u + index]);
        x[SMALL_STRIDE + index] = f32(feature_rows[row1 * {TEMPLATE_FEATURE_WIDTH}u + index]);"#
        );
        let new_load = r#"        if (index >= 276u) { break; }
        tmp1[index] = 0.0;
        tmp1[LARGE_STRIDE + index] = 0.0;
        if (index < 275u) {
            tmp1[index] = feature_rows[row0 * 275u + index];
            tmp1[LARGE_STRIDE + index] = feature_rows[row1 * 275u + index];
        }"#;
        replace(&mut source, &old_load, new_load, 1)?;
        replace(
            &mut source,
            &format!("shared_linear_x(BUF_TMP0_SILU, {TEMPLATE_FEATURE_WIDTH}u, 512u"),
            "shared_linear_tmp1(BUF_TMP0_SILU, 276u, 512u",
            1,
        )?;
        replace(&mut source, "let row1 = row0 + 1u;",
            "if (row0 >= params.row_count) { return; }\n    let row1 = min(row0 + 1u, params.row_count - 1u);", 1)?;
        replace(
            &mut source,
            "fn shared_store_v_and_v0(lane: u32)",
            "fn shared_store_v_and_v0(module_index: u32, lane: u32)",
            1,
        )?;
        replace(
            &mut source,
            "shared_store_v_and_v0(lane);",
            "shared_store_v_and_v0(module_index, lane);",
            1,
        )?;
        replace(
            &mut source,
            "fn shared_combine_v(lane: u32)",
            "fn shared_combine_v(module_index: u32, lane: u32)",
            1,
        )?;
        replace(
            &mut source,
            "shared_combine_v(lane);",
            "shared_combine_v(module_index, lane);",
            1,
        )?;
        replace(
            &mut source,
            "extra[V0_OFFSET + channel]",
            "stream_v0[module_index]",
            2,
        )?;
        replace(
            &mut source,
            "extra[EXTRA_STRIDE + V0_OFFSET + channel]",
            "stream_v0[5u + module_index]",
            2,
        )?;
        let schedule: Vec<_> = self
            .layer_schedule([3, 4, 2, 3, 4])
            .into_iter()
            .map(|(stream, layer)| format!("{}u", [0, 3, 7, 9, 12][stream] + layer))
            .collect();
        replace(
            &mut source,
            "    var layer_index = 0u;",
            &format!(
                "    let layer_order = array<u32, 16>({});\n    var layer_index = 0u;",
                schedule.join(", ")
            ),
            1,
        )?;
        replace(
            &mut source,
            "let layer_info = model_metadata.layers[layer_index];",
            "let layer_info = model_metadata.layers[layer_order[layer_index]];",
            1,
        )?;
        replace(
            &mut source,
            "probabilities[row0] = sigmoid(tmp1[0] + bias);",
            "probabilities[row0] = tmp1[0] + bias;",
            1,
        )?;
        replace(
            &mut source,
            "probabilities[row1] = sigmoid(tmp1[LARGE_STRIDE] + bias);",
            "if (row1 != row0) { probabilities[row1] = tmp1[LARGE_STRIDE] + bias; }",
            1,
        )?;
        Ok(source)
    }
}
