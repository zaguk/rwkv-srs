//! V5o's observational half arithmetic reuses V1's shader generator. Only the
//! feature width, stream schedule, carry ownership, bindings and binary head
//! differ. None of these pipelines participate in state-producing replay.

use super::*;
use crate::model::gpu::{
    compile_public_prediction_math, GpuPrecision, PredictionMath, PredictionShaderLayout,
};

// The ordinary FP32 prediction pipelines have already been compiled. `None`
// selects those pipelines; only observational half pipelines are added here.
pub(super) fn select_pipeline<T>(
    requested: Option<PredictionMath>,
    experiment: Option<GpuPrecision>,
    cooperative: bool,
    mut compile: impl FnMut(GpuPrecision) -> Result<T>,
) -> Result<(Option<GpuPrecision>, Option<T>, Option<String>)> {
    if let Some(requested) = requested {
        let (precision, pipeline, reason) =
            compile_public_prediction_math(requested, cooperative, |precision| {
                if precision == GpuPrecision::StateF16FullF32 {
                    Ok(None)
                } else {
                    compile(precision).map(Some)
                }
            })?;
        Ok((pipeline.as_ref().map(|_| precision), pipeline, reason))
    } else if let Some(precision) = experiment {
        ensure!(
            precision != GpuPrecision::FullF16WidePartials8 || cooperative,
            "experimental cooperative half heads require compatible subgroup support"
        );
        Ok((Some(precision), Some(compile(precision)?), None))
    } else {
        Ok((None, None, None))
    }
}

fn replace(source: &mut String, old: &str, new: &str, count: usize) -> Result<()> {
    ensure!(
        source.matches(old).count() == count,
        "V5o half prediction template changed: expected {count} matches for {old:?}"
    );
    *source = source.replace(old, new);
    Ok(())
}

pub(super) fn shader_source(
    packed: &PackedBinaryModel,
    state_precision: PredictionStatePrecision,
    math: GpuPrecision,
    half_features: bool,
    packed_carry: bool,
) -> Result<String> {
    let mut source = PredictionShaderLayout {
        feature_stride: super::super::gpu::FEATURE_DIM,
        features_input: packed.features_input,
        features_norm: packed.features_norm,
        features_output: packed.features_output,
        prehead_norm: packed.prehead_norm,
        head_p: packed.head_p,
        p_linear: packed.pass_linear,
    }
    .shared_half_source(math)?;

    // The V1 single-row entry point has a different model schedule and is not
    // part of this module. Shared helpers remain byte-identical to V1.
    let single_entry = source
        .find("\nfn predict(\n")
        .context("V1 single-row entry point missing")?;
    let single_start = source[..single_entry]
        .rfind("@compute")
        .context("V1 single-row compute attribute missing")?;
    source.truncate(single_start);

    // Remap in one pass through temporary names to avoid binding collisions.
    for (old, new) in [
        (0, 17),
        (1, 2),
        (2, 16),
        (3, 9),
        (4, 11),
        (5, 12),
        (6, 13),
        (7, 14),
        (8, 15),
        (9, 1),
    ] {
        replace(
            &mut source,
            &format!("@binding({old})"),
            &format!("@binding(V5O_{new})"),
            1,
        )?;
    }
    source = source.replace("V5O_", "");
    if !half_features {
        replace(
            &mut source,
            "feature_rows: array<f16>",
            "feature_rows: array<f32>",
            1,
        )?;
    }
    if state_precision == PredictionStatePrecision::F32 {
        for name in ["card", "deck", "note", "preset", "global"] {
            replace(
                &mut source,
                &format!("{name}_states: array<f16>"),
                &format!("{name}_states: array<f32>"),
                1,
            )?;
            replace(
                &mut source,
                &format!("return {name}_states[offset];"),
                &format!("return f16({name}_states[offset]);"),
                1,
            )?;
        }
    }
    source.push_str(
        r#"
struct DispatchParams {
    row_count: u32, module_index: u32, layer_index: u32, local_layer: u32,
    layers: u32, segment_count: u32, dispatch_width: u32, _pad1: u32,
};
@group(1) @binding(0) var<uniform> params: DispatchParams;
var<private> stream_v0: array<Math, 10>;
"#,
    );
    replace(
        &mut source,
        "let row0 = workgroup.x * SHARED_ROWS;",
        "let row0 = (workgroup.x + workgroup.y * params.dispatch_width) * SHARED_ROWS;",
        1,
    )?;
    replace(&mut source, "let row1 = row0 + 1u;",
        "if (row0 >= params.row_count) { return; }\n    let row1 = min(row0 + 1u, params.row_count - 1u);", 1)?;
    replace(
        &mut source,
        r#"        if (index >= 92u) { break; }
        x[index] = Math(feature_rows[row0 * 92u + index]);
        x[SMALL_STRIDE + index] = Math(feature_rows[row1 * 92u + index]);"#,
        r#"        if (index >= 276u) { break; }
        tmp1[index] = 0.0;
        tmp1[LARGE_STRIDE + index] = 0.0;
        if (index < 275u) {
            tmp1[index] = Math(feature_rows[row0 * 275u + index]);
            tmp1[LARGE_STRIDE + index] = Math(feature_rows[row1 * 275u + index]);
        }"#,
        1,
    )?;
    replace(
        &mut source,
        "shared_linear_x(BUF_TMP0_SILU, 92u, 512u",
        "shared_linear_tmp1(BUF_TMP0_SILU, 276u, 512u",
        1,
    )?;
    for name in ["shared_store_v_and_v0", "shared_combine_v"] {
        replace(
            &mut source,
            &format!("fn {name}(lane: u32)"),
            &format!("fn {name}(module_index: u32, lane: u32)"),
            1,
        )?;
        replace(
            &mut source,
            &format!("{name}(lane);"),
            &format!("{name}(module_index, lane);"),
            1,
        )?;
    }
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
    if packed_carry {
        // Naga cannot lower the WGSL vec2<f16>/u32 bitcast overload yet. Widen
        // already-half values for the portable packing builtins instead.
        // This changes only private observational carry representation, not
        // any state-producing computation.
        replace(
            &mut source,
            "var<private> stream_v0: array<Math, 10>;",
            "var<private> stream_v0: array<u32, 5>;",
            1,
        )?;
        replace(&mut source, "stream_v0[module_index] = value0;", "", 1)?;
        replace(
            &mut source,
            "stream_v0[5u + module_index] = value1;",
            "stream_v0[module_index] = pack2x16float(vec2<f32>(f32(value0), f32(value1)));",
            1,
        )?;
        replace(
            &mut source,
            "stream_v0[module_index] - projected0",
            "Math(unpack2x16float(stream_v0[module_index]).x) - projected0",
            1,
        )?;
        replace(
            &mut source,
            "stream_v0[5u + module_index] - projected1",
            "Math(unpack2x16float(stream_v0[module_index]).y) - projected1",
            1,
        )?;
    }
    let order = packed
        .architecture
        .layer_schedule([3, 4, 2, 3, 4])
        .into_iter()
        .map(|(stream, layer)| format!("{}u", [0, 3, 7, 9, 12][stream] + layer))
        .collect::<Vec<_>>()
        .join(", ");
    replace(
        &mut source,
        "    var layer_index = 0u;",
        &format!("    let layer_order = array<u32, 16>({order});\n    var layer_index = 0u;"),
        1,
    )?;
    replace(
        &mut source,
        "let layer_info = model_metadata.layers[layer_index];",
        "let layer_info = model_metadata.layers[layer_order[layer_index]];",
        1,
    )?;

    let head_start = source
        .find("    shared_linear_tmp0(BUF_TMP1, 512u, 4u,")
        .context("V1 shared probability head missing")?;
    let head_end = head_start
        + source[head_start..]
            .find("\n}")
            .context("V1 shared probability head end missing")?;
    source.replace_range(
        head_start..head_end,
        &format!(
            r#"    shared_linear_tmp0(BUF_TMP1, 512u, 1u, {}u, {}u, lane);
    if (lane == 0u) {{
        probabilities[row0] = f32(tmp1[0]);
        if (row1 != row0) {{ probabilities[row1] = f32(tmp1[LARGE_STRIDE]); }}
    }}"#,
            packed.pass_linear.weight, packed.pass_linear.bias
        ),
    );
    Ok(source)
}

pub(super) fn compile(
    context: &GpuContext,
    packed: &PackedBinaryModel,
    state_precision: PredictionStatePrecision,
    math: GpuPrecision,
    half_features: bool,
) -> Result<wgpu::ComputePipeline> {
    ensure!(
        context.shader_f16,
        "V5o FP16 math requires executable shader-f16"
    );
    ensure!(
        packed.half_values.iter().all(|value| value.is_finite()),
        "V5o FP16 math requires finite half-packed weights"
    );
    let packed_carry =
        !std::env::var("RWKV_SRS_V5O_GPU_HALF_PACKED_CARRY").is_ok_and(|value| value == "0");
    let source = shader_source(packed, state_precision, math, half_features, packed_carry)?;
    let scope = context
        .device
        .push_error_scope(wgpu::ErrorFilter::Validation);
    let module = context
        .device
        .create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("rwkv-srs V5o observational half arithmetic"),
            source: wgpu::ShaderSource::Wgsl(Cow::Owned(source)),
        });
    let pipeline = create_pipeline(context, &module, "predict_shared_rows")?;
    if let Some(error) = pollster::block_on(scope.pop()) {
        bail!("could not compile V5o {} prediction: {error}", math.name());
    }
    Ok(pipeline)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn public_selection_falls_back_without_changing_default_or_diagnostics() {
        for cooperative in [false, true] {
            let mut attempts = Vec::new();
            let (math, pipeline, reason) =
                select_pipeline::<()>(Some(PredictionMath::Fp16), None, cooperative, |math| {
                    attempts.push(math);
                    bail!("injected shader or execution-probe failure")
                })
                .unwrap();
            assert!(math.is_none() && pipeline.is_none());
            assert!(reason
                .unwrap()
                .contains("injected shader or execution-probe failure"));
            assert_eq!(attempts.len(), if cooperative { 2 } else { 1 });

            let (math, pipeline, reason) =
                select_pipeline(Some(PredictionMath::Fp16), None, cooperative, |math| {
                    if math == GpuPrecision::FullF16WidePartials8 {
                        bail!("injected optimized shader failure");
                    }
                    Ok(17)
                })
                .unwrap();
            assert_eq!(math, Some(GpuPrecision::FullF16Readout4));
            assert_eq!(pipeline, Some(17));
            assert!(reason.is_some());
        }
        for requested in [None, Some(PredictionMath::Fp32)] {
            let result =
                select_pipeline::<()>(requested, None, true, |_| panic!("unexpected half compile"))
                    .unwrap();
            assert_eq!(result, (None, None, None));
        }
        // Explicit FP32 ignores even an incompatible diagnostic kernel.
        let result = select_pipeline::<()>(
            Some(PredictionMath::Fp32),
            Some(GpuPrecision::FullF16WidePartials8),
            false,
            |_| panic!("unexpected half compile"),
        )
        .unwrap();
        assert_eq!(result, (None, None, None));
        // Private benchmark failures remain visible rather than timing FP32
        // accidentally under a half-kernel label.
        assert!(
            select_pipeline::<()>(None, Some(GpuPrecision::FullF16Readout4), true, |_| bail!(
                "diagnostic failure"
            ))
            .is_err()
        );
    }

    #[test]
    fn half_templates_preserve_v5o_schedule_and_exclude_processing_entry_points() {
        let weights = crate::v5o::weights::fabricated_weights();
        let packed =
            PackedBinaryModel::from_backbone(&weights.backbone, BinaryGpuArchitecture::V5o)
                .unwrap();
        for storage in [PredictionStatePrecision::F32, PredictionStatePrecision::F16] {
            for math in [
                GpuPrecision::FullF16Readout4,
                GpuPrecision::FullF16WidePartials8,
            ] {
                for (half_features, packed_carry) in
                    [(false, false), (false, true), (true, false), (true, true)]
                {
                    let source =
                        shader_source(&packed, storage, math, half_features, packed_carry).unwrap();
                    assert!(source.contains(if half_features {
                        "feature_rows: array<f16>"
                    } else {
                        "feature_rows: array<f32>"
                    }));
                    assert!(!source.contains("/*__"));
                    assert!(source.contains("alias Math = f16;"));
                    assert_eq!(source.matches("@compute").count(), 1);
                    assert!(source.contains("fn predict_shared_rows("));
                    assert!(!source.contains("fn predict("));
                    assert!(!source.contains("run_module_layer"));
                    if packed_carry {
                        assert!(!source.contains("stream_v0[5u + module_index]"));
                        assert!(source.contains("stream_v0: array<u32, 5>"));
                        assert!(
                            source.contains("pack2x16float(vec2<f32>(f32(value0), f32(value1)))")
                        );
                        assert!(source.contains("Math(unpack2x16float(stream_v0[module_index]).y)"));
                    } else {
                        assert!(source.contains("stream_v0[5u + module_index]"));
                    }
                    assert!(source.contains("array<u32, 16>(0u, 3u, 7u, 9u, 12u, 1u, 4u, 8u, 10u, 13u, 2u, 5u, 11u, 14u, 6u, 15u)"));
                    assert!(source.contains("shared_linear_tmp1(BUF_TMP0_SILU, 276u, 512u"));
                    assert!(source.contains("if (row1 != row0)"));
                    assert!(source.contains("probabilities[row0] = f32(tmp1[0]);"));
                    assert_eq!(source.matches("@group(0) @binding(").count(), 10);
                    assert_eq!(source.matches("@group(1) @binding(").count(), 1);
                    assert!(source.contains(&format!("card_states: array<{}>", storage.name())));
                    assert_eq!(
                        source.contains("fn half_thin_linear_"),
                        math == GpuPrecision::FullF16WidePartials8
                    );
                }
            }
        }
    }

    #[test]
    #[ignore = "requires a hardware GPU with FP16 support"]
    fn packed_carry_preserves_every_finite_half_value() -> Result<()> {
        use wgpu::util::DeviceExt;

        let _guard = crate::gpu::gpu_test_guard();
        let context = GpuContext::new(crate::gpu::GpuOperation::Predict)?;
        let values: Vec<[f32; 2]> = (0..=u16::MAX)
            .filter(|bits| bits & 0x7c00 != 0x7c00)
            .map(|bits| {
                [
                    f16::from_bits(bits).to_f32(),
                    f16::from_bits(bits ^ 0x8000).to_f32(),
                ]
            })
            .collect();
        let source = format!(
            r#"
enable f16;
@group(0) @binding(0) var<storage, read> input: array<vec2<f32>>;
@group(0) @binding(1) var<storage, read_write> output: array<u32>;
@compute @workgroup_size(256)
fn test(@builtin(global_invocation_id) id: vec3<u32>) {{
    if (id.x >= {}u) {{ return; }}
    let value0 = f16(input[id.x].x);
    let value1 = f16(input[id.x].y);
    let packed = pack2x16float(vec2<f32>(f32(value0), f32(value1)));
    output[id.x * 3u] = packed;
    output[id.x * 3u + 1u] = bitcast<u32>(f32(f16(unpack2x16float(packed).x)));
    output[id.x * 3u + 2u] = bitcast<u32>(f32(f16(unpack2x16float(packed).y)));
}}
"#,
            values.len()
        );
        let scope = context
            .device
            .push_error_scope(wgpu::ErrorFilter::Validation);
        let shader = context
            .device
            .create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some("V5o packed carry finite-half regression"),
                source: wgpu::ShaderSource::Wgsl(Cow::Owned(source)),
            });
        let pipeline = create_pipeline(&context, &shader, "test")?;
        if let Some(error) = pollster::block_on(scope.pop()) {
            bail!("packed carry regression shader: {error}");
        }
        let input = context
            .device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: None,
                contents: bytemuck::cast_slice(&values),
                usage: wgpu::BufferUsages::STORAGE,
            });
        let bytes = (values.len() * 3 * size_of::<u32>()) as u64;
        let output = context.device.create_buffer(&wgpu::BufferDescriptor {
            label: None,
            size: bytes,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let readback = context.device.create_buffer(&wgpu::BufferDescriptor {
            label: None,
            size: bytes,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let bindings = context
            .device
            .create_bind_group(&wgpu::BindGroupDescriptor {
                label: None,
                layout: &pipeline.get_bind_group_layout(0),
                entries: &[binding(0, &input), binding(1, &output)],
            });
        let mut encoder = context.device.create_command_encoder(&Default::default());
        {
            let mut pass = encoder.begin_compute_pass(&Default::default());
            pass.set_pipeline(&pipeline);
            pass.set_bind_group(0, &bindings, &[]);
            pass.dispatch_workgroups(values.len().div_ceil(256) as u32, 1, 1);
        }
        encoder.copy_buffer_to_buffer(&output, 0, &readback, 0, bytes);
        let submission = context.queue.submit([encoder.finish()]);
        let (sender, receiver) = mpsc::sync_channel(1);
        readback
            .slice(..)
            .map_async(wgpu::MapMode::Read, move |result| {
                let _ = sender.send(result);
            });
        context.device.poll(wgpu::PollType::Wait {
            submission_index: Some(submission),
            timeout: None,
        })?;
        receiver.recv()??;
        let mapped = readback.slice(..).get_mapped_range()?;
        let words: &[u32] = bytemuck::cast_slice(&mapped);
        for (input, result) in values.iter().zip(words.chunks_exact(3)) {
            let packed = u32::from(f16::from_f32(input[0]).to_bits())
                | (u32::from(f16::from_f32(input[1]).to_bits()) << 16);
            assert_eq!(result, &[packed, input[0].to_bits(), input[1].to_bits()]);
        }
        drop(mapped);
        readback.unmap();
        Ok(())
    }
}
