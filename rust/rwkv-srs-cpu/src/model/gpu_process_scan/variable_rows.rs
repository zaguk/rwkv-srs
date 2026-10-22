//! Optional-query scheduling around the shared RWKV-7 scan equations.
//! V1/binary model retain their original generated shader byte-for-byte. V5o supplies
//! model-row counts and a commit bit instead of inventing query/answer pairs.

use super::*;

fn precise_decay_source(source: String, precise_decay: bool) -> Result<String> {
    if !precise_decay {
        return Ok(source);
    }
    super::super::gpu_decay::shader_source(source, super::super::gpu_decay::DecaySite::Scan)
}

pub(super) fn fused_shader_source(precise_decay: bool) -> Result<String> {
    precise_decay_source(
        fp16_storage_shader(include_str!("../gpu_process_fused_projections.wgsl").to_owned()),
        precise_decay,
    )
}

pub(super) fn shader_source(
    transform_workgroup_size: usize,
    precise_decay: bool,
    independent_replay_heads: bool,
) -> Result<String> {
    let mut source = scan_module_shader_source(transform_workgroup_size)?;
    for (old, new) in [
        (
            "const ROW_LAST_PROCESS: u32 = 2u;",
            "const ROW_LAST_PROCESS: u32 = 2u;\nconst ROW_COMMIT: u32 = 4u;",
        ),
        (
            "const CHUNK_LAST: u32 = 1u;",
            "const CHUNK_LAST: u32 = 1u;\nconst CHUNK_PRESERVE_STATE: u32 = 2u;",
        ),
        (
            "        let input_row = chunk_info.start_row + review * 2u + 1u;",
            r#"        let input_row = chunk_info.start_row + review;
        if ((row_metadata[input_row].flags & ROW_COMMIT) == 0u) {
            review += 1u;
            continue;
        }"#,
        ),
        (
            r#"        let query_row = chunk_info.start_row + review * 2u;
        time_output_rows[query_row * CHANNELS + lane] =
            candidate_output(query_row, lane, &state);
        let process_row = query_row + 1u;
        time_output_rows[process_row * CHANNELS + lane] =
            process_output(process_row, lane, &state);"#,
            r#"        let row = chunk_info.start_row + review;
        if ((row_metadata[row].flags & ROW_COMMIT) != 0u) {
            time_output_rows[row * CHANNELS + lane] = process_output(row, lane, &state);
        } else {
            time_output_rows[row * CHANNELS + lane] = candidate_output(row, lane, &state);
        }"#,
        ),
    ] {
        ensure!(
            source.matches(old).count() == 1,
            "shared optional-query scan template changed: expected one match for {old:?}"
        );
        source = source.replace(old, new);
    }
    let old = "if ((chunk_info.flags & CHUNK_LAST) != 0u) {";
    ensure!(
        source.matches(old).count() == 2,
        "shared scan final-state publication template changed"
    );
    source = source.replace(
        old,
        "if ((chunk_info.flags & (CHUNK_LAST | CHUNK_PRESERVE_STATE)) == CHUNK_LAST) {",
    );
    if independent_replay_heads {
        // Each head owns disjoint state and output lanes. Keep the complete
        // per-lane recurrence unchanged, but schedule its four heads separately.
        // Y carries the head so the existing X dispatch ceiling is unchanged.
        for entry in ["replay_chunks", "replay_chunks_state_only"] {
            let old = format!(
                r#"@compute @workgroup_size(128)
fn {entry}(
    @builtin(workgroup_id) workgroup: vec3<u32>,
    @builtin(local_invocation_id) local: vec3<u32>,
) {{
    let chunk = workgroup.x;
    let lane = local.x;"#
            );
            ensure!(
                source.matches(&old).count() == 1,
                "shared replay entry template changed: {entry}"
            );
            let new = old
                .replace("@workgroup_size(128)", "@workgroup_size(32)")
                .replace(
                    "let lane = local.x;",
                    "let lane = workgroup.y * HEAD_SIZE + local.x;",
                );
            source = source.replace(&old, &new);
        }
    }
    precise_decay_source(source, precise_decay)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model::gpu_decay::DECAY_EXP;

    #[test]
    fn optional_query_shader_validates_for_every_transform_workgroup() {
        for (size, precise_decay, independent_heads) in [128, 256, 512, 1024]
            .into_iter()
            .flat_map(|size| [false, true].map(|precise| (size, precise)))
            .flat_map(|(size, precise)| [false, true].map(|heads| (size, precise, heads)))
        {
            let source = shader_source(size, precise_decay, independent_heads).unwrap();
            let module = wgpu::naga::front::wgsl::parse_str(&source).unwrap();
            wgpu::naga::valid::Validator::new(
                wgpu::naga::valid::ValidationFlags::all(),
                wgpu::naga::valid::Capabilities::all(),
            )
            .validate(&module)
            .unwrap();
            assert!(!source.contains("review * 2u"));
            assert!(source.contains("const ROW_COMMIT: u32 = 4u;"));
            assert!(source.contains("const CHUNK_PRESERVE_STATE: u32 = 2u;"));
            assert_eq!(source.contains("fn v5o_decay_exp"), precise_decay);
            assert_eq!(
                source
                    .matches("let lane = workgroup.y * HEAD_SIZE + local.x;")
                    .count(),
                if independent_heads { 2 } else { 0 }
            );
        }
        for precise_decay in [false, true] {
            let source = fused_shader_source(precise_decay).unwrap();
            let module = wgpu::naga::front::wgsl::parse_str(&source).unwrap();
            wgpu::naga::valid::Validator::new(
                wgpu::naga::valid::ValidationFlags::all(),
                wgpu::naga::valid::Capabilities::all(),
            )
            .validate(&module)
            .unwrap();
        }
    }

    #[test]
    fn v5o_decay_polynomial_is_accurate_over_its_gpu_domain() {
        let _guard = crate::gpu::gpu_test_guard();
        let context = match GpuContext::new(GpuOperation::Process) {
            Ok(context) => context,
            Err(error) if error.to_string().contains("no hardware GPU adapter") => return,
            Err(error) => panic!("GPU initialization failed: {error:#}"),
        };
        let count = 65537usize;
        let shader = compile_shader(
            &context,
            "V5o decay accuracy probe",
            format!(
                r#"{DECAY_EXP}
@group(0) @binding(0) var<storage, read_write> values: array<f32>;
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {{
    if (id.x >= {count}u) {{ return; }}
    let x = -0.60653066 * f32(id.x) / 65536.0;
    values[id.x * 3u] = x;
    values[id.x * 3u + 1u] = exp(x);
    values[id.x * 3u + 2u] = v5o_decay_exp(x);
}}
"#
            ),
        )
        .unwrap();
        let pipeline = compute_pipeline(&context, &shader, "main", None).unwrap();
        let output = context
            .create_buffer(&wgpu::BufferDescriptor {
                label: Some("V5o decay accuracy probe"),
                size: (count * 3 * 4) as u64,
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
                mapped_at_creation: false,
            })
            .unwrap();
        let binding = context
            .device
            .create_bind_group(&wgpu::BindGroupDescriptor {
                label: None,
                layout: &pipeline.get_bind_group_layout(0),
                entries: &[wgpu::BindGroupEntry {
                    binding: 0,
                    resource: output.as_entire_binding(),
                }],
            });
        let mut encoder = context
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor { label: None });
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: None,
                timestamp_writes: None,
            });
            pass.set_pipeline(&pipeline);
            pass.set_bind_group(0, &binding, &[]);
            pass.dispatch_workgroups(count.div_ceil(64) as u32, 1, 1);
        }
        context.queue.submit([encoder.finish()]);
        let (sender, receiver) = mpsc::sync_channel(1);
        wgpu::util::DownloadBuffer::read_buffer(
            &context.device,
            &context.queue,
            &output.slice(..),
            move |result| {
                let _ = sender.send(result.map(|buffer| buffer.to_vec()));
            },
        );
        context
            .device
            .poll(wgpu::PollType::wait_indefinitely())
            .unwrap();
        let bytes = receiver.recv().unwrap().unwrap();
        let values = bytemuck::cast_slice::<u8, f32>(&bytes);
        let mut max_ulp = [0; 2];
        let mut non_exact = [0; 2];
        for row in values.chunks_exact(3) {
            let reference = (f64::from(row[0]).exp() as f32).to_bits();
            for variant in 0..2 {
                let error = row[1 + variant].to_bits().abs_diff(reference);
                max_ulp[variant] = max_ulp[variant].max(error);
                non_exact[variant] += usize::from(error != 0);
            }
        }
        eprintln!(
            "V5o outer-decay exp probe: max ULP {max_ulp:?}, non-exact {non_exact:?} / {count}"
        );
        assert!(max_ulp[1] <= 1);
    }
}
