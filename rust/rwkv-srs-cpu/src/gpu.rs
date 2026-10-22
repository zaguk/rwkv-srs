use std::borrow::Cow;
use std::sync::mpsc;

use anyhow::{anyhow, bail, ensure, Context, Result};
use half::f16;
use pyo3::exceptions::{PyRuntimeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::PyDict;
use thiserror::Error;
use wgpu::util::DeviceExt;

#[cfg(test)]
pub(crate) fn gpu_test_guard() -> std::sync::MutexGuard<'static, ()> {
    use std::sync::{Mutex, OnceLock};

    static GPU_TEST_LOCK: OnceLock<Mutex<()>> = OnceLock::new();
    GPU_TEST_LOCK
        .get_or_init(|| Mutex::new(()))
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
}

const PREDICT_STORAGE_BUFFERS: u32 = 10;
const PROCESS_STORAGE_BUFFERS: u32 = 19;
const PREDICT_WORKGROUP_STORAGE_BYTES: u32 = 6_912;
// Unoptimized one-row V5o fused predictor: binary model scratch, 276 rather than 128
// input coordinates, and five independent 128-value first-layer carries.
// Account for the selected carry/input-scratch reuse below; preflight must
// match the actual compiled workgroup arrays, including diagnostic controls.
pub(crate) const V5O_WORKGROUP_STORAGE_BYTES: u32 =
    PREDICT_WORKGROUP_STORAGE_BYTES + (276 - 128 + 5 * 128) * 4;
pub(crate) const V5O_PRIVATE_CARRY_STORAGE_BYTES: u32 = V5O_WORKGROUP_STORAGE_BYTES - 5 * 128 * 4;
pub(crate) const fn v5o_workgroup_storage_bytes(
    private_carry: bool,
    reuse_feature_scratch: bool,
) -> u32 {
    let bytes = if private_carry {
        V5O_PRIVATE_CARRY_STORAGE_BYTES
    } else {
        V5O_WORKGROUP_STORAGE_BYTES
    };
    if reuse_feature_scratch {
        bytes - (276 - 128) * 4
    } else {
        bytes
    }
}
// Keep this sum aligned with the workgroup arrays in
// model/gpu_process_fused_projections.wgsl. The default process path requires
// those fused shaders, so adapter selection must enforce their complete shared
// memory footprint rather than the smaller compatibility shader's footprint.
const PROCESS_WORKGROUP_STORAGE_FLOATS: u32 = 3 * 512 + 64 + 32 + 2_048 + 256;
const PROCESS_WORKGROUP_STORAGE_BYTES: u32 =
    PROCESS_WORKGROUP_STORAGE_FLOATS * std::mem::size_of::<f32>() as u32;
const DEFAULT_RESOURCE_MEMORY_THRESHOLD_PERCENT: u8 = 90;
const DEFAULT_DEVICE_LOSS_MEMORY_THRESHOLD_PERCENT: u8 = 95;

pyo3::create_exception!(
    _native,
    NativeGpuError,
    PyRuntimeError,
    "Internal operational GPU failure. Use rwkv_srs.GpuError from Python."
);
pyo3::create_exception!(
    _native,
    NativeGpuOutOfMemoryError,
    NativeGpuError,
    "Internal GPU allocation failure. Use rwkv_srs.GpuOutOfMemoryError from Python."
);
pyo3::create_exception!(
    _native,
    NativeGpuUnavailableError,
    NativeGpuError,
    "Internal GPU initialization failure. Use rwkv_srs.GpuUnavailableError from Python."
);
pyo3::create_exception!(
    _native,
    NativeGpuStateLostError,
    NativeGpuError,
    "Internal authoritative GPU-state loss. Use rwkv_srs.GpuExecutionError from Python."
);

const FP16_PROBE_SHADER: &str = r#"
enable f16;

@group(0) @binding(0)
var<storage, read> input_values: array<f16>;

@group(0) @binding(1)
var<storage, read_write> output_values: array<f16>;

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) invocation: vec3<u32>) {
    let index = invocation.x;
    if (index < 4u) {
        output_values[index] = input_values[index] * 2.0h + 1.0h;
    }
}
"#;

/// Shared GPU objects used by the predictor and its state cache.
///
/// The instance and adapter are retained for the lifetime of the device. The
/// fields intentionally remain private until the prediction backend is added;
/// this keeps adapter policy in one place.
pub(crate) struct GpuContext {
    _instance: wgpu::Instance,
    _adapter: wgpu::Adapter,
    pub(crate) device: wgpu::Device,
    pub(crate) queue: wgpu::Queue,
    pub(crate) info: wgpu::AdapterInfo,
    pub(crate) limits: wgpu::Limits,
    pub(crate) timestamp_queries: bool,
    pub(crate) subgroup_operations: bool,
    pub(crate) shader_f16: bool,
    pub(crate) feature_retry_count: usize,
    pub(crate) feature_fallback_reason: Option<String>,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) enum GpuOperation {
    Predict,
    Process,

    V5o {
        private_carry: bool,
        reuse_feature_scratch: bool,
    },
}

impl GpuOperation {
    pub(crate) fn parse(value: &str) -> Result<Self> {
        match value {
            "predict" => Ok(Self::Predict),
            "process" => Ok(Self::Process),
            _ => bail!("GPU operation must be 'predict' or 'process'; got {value:?}"),
        }
    }

    fn name(self) -> &'static str {
        match self {
            Self::Predict => "predict",
            Self::Process => "process",

            Self::V5o { .. } => "V5o",
        }
    }

    fn required_workgroup_storage_bytes(self) -> u32 {
        match self {
            Self::Predict => PREDICT_WORKGROUP_STORAGE_BYTES,
            Self::Process => PROCESS_WORKGROUP_STORAGE_BYTES,

            Self::V5o {
                private_carry,
                reuse_feature_scratch,
            } => v5o_workgroup_storage_bytes(private_carry, reuse_feature_scratch),
        }
    }

    fn adapter_supported(self, features: wgpu::Features, limits: &wgpu::Limits) -> bool {
        let enough_workgroup_storage =
            limits.max_compute_workgroup_storage_size >= self.required_workgroup_storage_bytes();
        match self {
            Self::Predict => {
                enough_workgroup_storage
                    && features.contains(wgpu::Features::SHADER_F16)
                    && limits.max_storage_buffers_per_shader_stage >= PREDICT_STORAGE_BUFFERS
                    && limits.max_compute_invocations_per_workgroup >= 64
                    && limits.max_compute_workgroup_size_x >= 64
            }
            Self::Process => {
                enough_workgroup_storage
                    && limits.max_storage_buffers_per_shader_stage >= PROCESS_STORAGE_BUFFERS
                    && limits.max_compute_invocations_per_workgroup >= 256
                    && limits.max_compute_workgroup_size_x >= 256
            }

            Self::V5o { .. } => {
                enough_workgroup_storage
                    && limits.max_storage_buffers_per_shader_stage >= PREDICT_STORAGE_BUFFERS
                    && limits.max_compute_invocations_per_workgroup >= 128
                    && limits.max_compute_workgroup_size_x >= 128
            }
        }
    }

    fn mandatory_features(self) -> wgpu::Features {
        match self {
            // V1 prediction has no FP32-state shader. binary-model has an independent
            // FP32 path, and both processing implementations are FP32.
            Self::Predict => wgpu::Features::SHADER_F16,
            Self::Process | Self::V5o { .. } => wgpu::Features::empty(),
        }
    }
}

fn push_unique_features(output: &mut Vec<wgpu::Features>, features: wgpu::Features) {
    if !output.contains(&features) {
        output.push(features);
    }
}

/// Return device-feature requests from most capable to least capable.
///
/// Drivers occasionally advertise an optional feature that fails device
/// creation. Timestamp queries are observational, subgroups have portable
/// kernels, and binary-model has a complete FP32 implementation, so none of those
/// failures should make an otherwise usable adapter unavailable. Keep F16 as
/// long as possible for binary-model before finally requesting the minimal FP32 device.
fn device_feature_attempts(
    operation: GpuOperation,
    advertised: wgpu::Features,
    allow_optional_f16: bool,
) -> Vec<wgpu::Features> {
    let mandatory = operation.mandatory_features();
    let timestamp = advertised & wgpu::Features::TIMESTAMP_QUERY;
    let subgroup = advertised & wgpu::Features::SUBGROUP;
    let optional_f16 = if matches!(operation, GpuOperation::V5o { .. }) && allow_optional_f16 {
        advertised & wgpu::Features::SHADER_F16
    } else {
        wgpu::Features::empty()
    };

    let mut attempts = Vec::with_capacity(5);
    push_unique_features(
        &mut attempts,
        mandatory | optional_f16 | subgroup | timestamp,
    );
    // Profiling is the first feature to sacrifice. Then isolate subgroup and
    // F16 failures so a broken optimization does not hide another usable one.
    push_unique_features(&mut attempts, mandatory | optional_f16 | subgroup);
    push_unique_features(&mut attempts, mandatory | optional_f16);
    push_unique_features(&mut attempts, mandatory | subgroup);
    push_unique_features(&mut attempts, mandatory);
    attempts
}

#[derive(Debug, Error)]
#[error("GPU out of memory while allocating {label}: {detail}")]
pub(crate) struct GpuOutOfMemory {
    label: String,
    detail: String,
}

pub(crate) fn is_gpu_out_of_memory(error: &anyhow::Error) -> bool {
    error.downcast_ref::<GpuOutOfMemory>().is_some()
}

pub(crate) fn py_gpu_error(error: anyhow::Error) -> PyErr {
    if is_gpu_out_of_memory(&error) {
        NativeGpuOutOfMemoryError::new_err(error.to_string())
    } else {
        NativeGpuError::new_err(error.to_string())
    }
}

pub(crate) fn py_gpu_unavailable_error(error: anyhow::Error) -> PyErr {
    if is_gpu_out_of_memory(&error) {
        NativeGpuOutOfMemoryError::new_err(error.to_string())
    } else {
        NativeGpuUnavailableError::new_err(error.to_string())
    }
}

pub(crate) fn py_gpu_unavailable(message: impl std::fmt::Display) -> PyErr {
    NativeGpuUnavailableError::new_err(message.to_string())
}

pub(crate) fn py_gpu_state_lost_error(error: anyhow::Error) -> PyErr {
    NativeGpuStateLostError::new_err(error.to_string())
}

pub(crate) fn register_exceptions(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add(
        "NativeGpuError",
        module.py().get_type_bound::<NativeGpuError>(),
    )?;
    module.add(
        "NativeGpuOutOfMemoryError",
        module.py().get_type_bound::<NativeGpuOutOfMemoryError>(),
    )?;
    module.add(
        "NativeGpuUnavailableError",
        module.py().get_type_bound::<NativeGpuUnavailableError>(),
    )?;
    module.add(
        "NativeGpuStateLostError",
        module.py().get_type_bound::<NativeGpuStateLostError>(),
    )?;
    Ok(())
}

fn adapter_score(info: &wgpu::AdapterInfo) -> i32 {
    use wgpu::DeviceType;

    match info.device_type {
        DeviceType::DiscreteGpu => 400,
        DeviceType::IntegratedGpu => 300,
        DeviceType::VirtualGpu => 200,
        DeviceType::Other => 100,
        DeviceType::Cpu => 0,
    }
}

impl GpuContext {
    pub(crate) fn new(operation: GpuOperation) -> Result<Self> {
        Self::new_with_optional_f16(operation, true)
    }

    pub(crate) fn new_v5o(
        allow_optional_f16: bool,
        private_carry: bool,
        reuse_feature_scratch: bool,
    ) -> Result<Self> {
        Self::new_with_optional_f16(
            GpuOperation::V5o {
                private_carry,
                reuse_feature_scratch,
            },
            allow_optional_f16,
        )
    }

    fn new_with_optional_f16(operation: GpuOperation, allow_optional_f16: bool) -> Result<Self> {
        let backends = wgpu::Backends::VULKAN | wgpu::Backends::METAL | wgpu::Backends::DX12;
        let mut descriptor = wgpu::InstanceDescriptor::new_without_display_handle();
        descriptor.backends = backends;
        descriptor.memory_budget_thresholds = wgpu::MemoryBudgetThresholds {
            for_resource_creation: Some(DEFAULT_RESOURCE_MEMORY_THRESHOLD_PERCENT),
            for_device_loss: Some(DEFAULT_DEVICE_LOSS_MEMORY_THRESHOLD_PERCENT),
        };
        descriptor = descriptor.with_env();
        let instance = wgpu::Instance::new(descriptor);

        let requested_name = std::env::var("RWKV_SRS_GPU_ADAPTER")
            .ok()
            .or_else(|| std::env::var("WGPU_ADAPTER_NAME").ok())
            .map(|value| value.to_lowercase());

        let mut compatible = pollster::block_on(instance.enumerate_adapters(backends))
            .into_iter()
            .filter_map(|adapter| {
                let info = adapter.get_info();
                let features = adapter.features();
                let limits = adapter.limits();
                let name_matches = requested_name
                    .as_ref()
                    .is_none_or(|requested| info.name.to_lowercase().contains(requested));
                let usable = info.device_type != wgpu::DeviceType::Cpu
                    && operation.adapter_supported(features, &limits)
                    && name_matches;
                usable.then_some((adapter_score(&info), adapter, info, features))
            })
            .collect::<Vec<_>>();

        compatible.sort_by_key(|(score, _, _, _)| *score);
        let (_, adapter, info, features) = compatible.pop().ok_or_else(|| {
            let requested = requested_name
                .as_deref()
                .map_or(String::new(), |name| format!(" matching {name:?}"));
            anyhow!(
                "no hardware GPU adapter{requested} satisfies the {} GPU requirements, \
                 including at least {} bytes of compute workgroup storage",
                operation.name(),
                operation.required_workgroup_storage_bytes(),
            )
        })?;

        let limits = adapter.limits();
        let feature_attempts = device_feature_attempts(operation, features, allow_optional_f16);
        let mut failures = Vec::new();
        let mut selected = None;
        for (attempt, required_features) in feature_attempts.into_iter().enumerate() {
            let device_descriptor = wgpu::DeviceDescriptor {
                label: Some("rwkv-srs predictor"),
                required_features,
                required_limits: limits.clone(),
                memory_hints: wgpu::MemoryHints::MemoryUsage,
                ..Default::default()
            };
            match pollster::block_on(adapter.request_device(&device_descriptor)) {
                Ok((device, queue)) => {
                    selected = Some((device, queue, required_features, attempt));
                    break;
                }
                Err(error) => failures.push(format!("features {required_features:?}: {error}")),
            }
        }
        let (device, queue, enabled_features, feature_retry_count) = selected.ok_or_else(|| {
            anyhow!(
                "could not create compute device for {} after capability fallback: {}",
                info.name,
                failures.join("; ")
            )
        })?;
        let feature_fallback_reason = (feature_retry_count != 0).then(|| failures.join("; "));
        let timestamp_queries = enabled_features.contains(wgpu::Features::TIMESTAMP_QUERY);
        let subgroup_operations = enabled_features.contains(wgpu::Features::SUBGROUP);
        let shader_f16 = enabled_features.contains(wgpu::Features::SHADER_F16);

        Ok(Self {
            _instance: instance,
            _adapter: adapter,
            device,
            queue,
            info,
            limits,
            timestamp_queries,
            subgroup_operations,
            shader_f16,
            feature_retry_count,
            feature_fallback_reason,
        })
    }

    pub(crate) fn create_buffer(
        &self,
        descriptor: &wgpu::BufferDescriptor<'_>,
    ) -> Result<wgpu::Buffer> {
        self.capture_resource_creation(descriptor.label.unwrap_or("unnamed GPU buffer"), || {
            self.device.create_buffer(descriptor)
        })
    }

    pub(crate) fn create_buffer_init(
        &self,
        descriptor: &wgpu::util::BufferInitDescriptor<'_>,
    ) -> Result<wgpu::Buffer> {
        self.capture_resource_creation(
            descriptor.label.unwrap_or("unnamed initialized GPU buffer"),
            || self.device.create_buffer_init(descriptor),
        )
    }

    pub(crate) fn write_buffer(
        &self,
        label: &str,
        buffer: &wgpu::Buffer,
        offset: u64,
        bytes: &[u8],
    ) -> Result<()> {
        self.capture_resource_creation(label, || self.queue.write_buffer(buffer, offset, bytes))
    }

    fn capture_resource_creation<T>(&self, label: &str, create: impl FnOnce() -> T) -> Result<T> {
        let out_of_memory = self.device.push_error_scope(wgpu::ErrorFilter::OutOfMemory);
        let resource = create();
        let out_of_memory_error = pollster::block_on(out_of_memory.pop());
        if let Some(error) = out_of_memory_error {
            return Err(GpuOutOfMemory {
                label: label.to_owned(),
                detail: error.to_string(),
            }
            .into());
        }
        Ok(resource)
    }

    pub(crate) fn fp16_probe(&self) -> Result<[f32; 4]> {
        ensure!(
            self.shader_f16,
            "FP16 compute probe requires an SHADER_F16-enabled device"
        );
        let input = [
            f16::from_f32(-2.0),
            f16::from_f32(-0.5),
            f16::from_f32(0.25),
            f16::from_f32(3.0),
        ];
        let input_buffer = self.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("rwkv-srs fp16 probe input"),
            contents: bytemuck::cast_slice(&input),
            usage: wgpu::BufferUsages::STORAGE,
        })?;
        let output_buffer = self.create_buffer(&wgpu::BufferDescriptor {
            label: Some("rwkv-srs fp16 probe output"),
            size: std::mem::size_of_val(&input) as u64,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        })?;

        let error_scope = self.device.push_error_scope(wgpu::ErrorFilter::Validation);
        let shader = self
            .device
            .create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some("rwkv-srs fp16 probe"),
                source: wgpu::ShaderSource::Wgsl(Cow::Borrowed(FP16_PROBE_SHADER)),
            });
        let pipeline = self
            .device
            .create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some("rwkv-srs fp16 probe"),
                layout: None,
                module: &shader,
                entry_point: Some("main"),
                compilation_options: Default::default(),
                cache: None,
            });
        if let Some(error) = pollster::block_on(error_scope.pop()) {
            bail!("FP16 compute probe shader could not compile: {error}");
        }
        let bind_group = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("rwkv-srs fp16 probe"),
            layout: &pipeline.get_bind_group_layout(0),
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: input_buffer.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: output_buffer.as_entire_binding(),
                },
            ],
        });
        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("rwkv-srs fp16 probe"),
            });
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("rwkv-srs fp16 probe"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&pipeline);
            pass.set_bind_group(0, &bind_group, &[]);
            pass.dispatch_workgroups(1, 1, 1);
        }
        self.queue.submit([encoder.finish()]);

        let (sender, receiver) = mpsc::sync_channel(1);
        wgpu::util::DownloadBuffer::read_buffer(
            &self.device,
            &self.queue,
            &output_buffer.slice(..),
            move |result| {
                let _ = sender.send(result.map(|buffer| buffer.to_vec()));
            },
        );
        self.device
            .poll(wgpu::PollType::wait_indefinitely())
            .context("FP16 compute probe did not complete")?;
        let bytes = receiver
            .recv()
            .context("FP16 compute probe readback callback was not invoked")?
            .context("FP16 compute probe readback failed")?;
        let values = bytemuck::try_cast_slice::<u8, f16>(&bytes).map_err(|error| {
            anyhow!("FP16 compute probe returned a malformed buffer: {error:?}")
        })?;
        if values.len() != 4 {
            bail!(
                "FP16 compute probe returned {} values, expected 4",
                values.len()
            );
        }
        let values = std::array::from_fn(|index| values[index].to_f32());
        let expected = [-3.0, 0.0, 1.5, 7.0];
        ensure!(
            values == expected,
            "FP16 compute probe returned {values:?}, expected {expected:?}"
        );
        Ok(values)
    }
}

#[pyfunction(name = "gpu_device_info", signature = (operation="predict"))]
#[allow(clippy::useless_conversion)]
pub(crate) fn gpu_device_info_py(py: Python<'_>, operation: &str) -> PyResult<Py<PyDict>> {
    let operation =
        GpuOperation::parse(operation).map_err(|error| PyValueError::new_err(error.to_string()))?;
    let context = GpuContext::new(operation).map_err(py_gpu_unavailable_error)?;
    let probe = if operation == GpuOperation::Predict {
        Some(context.fp16_probe().map_err(py_gpu_unavailable_error)?)
    } else {
        None
    };
    let dict = PyDict::new_bound(py);
    dict.set_item("operation", operation.name())?;
    dict.set_item("name", &context.info.name)?;
    dict.set_item("backend", format!("{:?}", context.info.backend))?;
    dict.set_item("device_type", format!("{:?}", context.info.device_type))?;
    dict.set_item("vendor_id", context.info.vendor)?;
    dict.set_item("device_id", context.info.device)?;
    dict.set_item("driver", &context.info.driver)?;
    dict.set_item("driver_info", &context.info.driver_info)?;
    dict.set_item("pci_bus_id", &context.info.device_pci_bus_id)?;
    dict.set_item("subgroup_min_size", context.info.subgroup_min_size)?;
    dict.set_item("subgroup_max_size", context.info.subgroup_max_size)?;
    dict.set_item("shader_f16", context.shader_f16)?;
    dict.set_item("timestamp_queries", context.timestamp_queries)?;
    dict.set_item("subgroup_operations", context.subgroup_operations)?;
    dict.set_item("feature_retry_count", context.feature_retry_count)?;
    dict.set_item(
        "feature_fallback_reason",
        context.feature_fallback_reason.as_deref(),
    )?;
    dict.set_item(
        "max_storage_buffer_binding_size",
        context.limits.max_storage_buffer_binding_size,
    )?;
    dict.set_item("max_buffer_size", context.limits.max_buffer_size)?;
    dict.set_item(
        "max_compute_workgroup_storage_size",
        context.limits.max_compute_workgroup_storage_size,
    )?;
    dict.set_item(
        "max_storage_buffers_per_shader_stage",
        context.limits.max_storage_buffers_per_shader_stage,
    )?;
    dict.set_item(
        "max_compute_invocations_per_workgroup",
        context.limits.max_compute_invocations_per_workgroup,
    )?;
    dict.set_item(
        "max_compute_workgroup_size_x",
        context.limits.max_compute_workgroup_size_x,
    )?;
    dict.set_item(
        "max_compute_workgroups_per_dimension",
        context.limits.max_compute_workgroups_per_dimension,
    )?;
    dict.set_item("fp16_probe", probe.map(|values| values.to_vec()))?;
    dict.set_item(
        "resource_memory_threshold_percent",
        DEFAULT_RESOURCE_MEMORY_THRESHOLD_PERCENT,
    )?;
    dict.set_item(
        "device_loss_memory_threshold_percent",
        DEFAULT_DEVICE_LOSS_MEMORY_THRESHOLD_PERCENT,
    )?;
    Ok(dict.unbind())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn adapter_preference_keeps_cpu_last() {
        let mut info = wgpu::AdapterInfo::new(wgpu::DeviceType::Cpu, wgpu::Backend::Vulkan);
        assert_eq!(adapter_score(&info), 0);
        info.device_type = wgpu::DeviceType::IntegratedGpu;
        assert_eq!(adapter_score(&info), 300);
        info.device_type = wgpu::DeviceType::DiscreteGpu;
        assert_eq!(adapter_score(&info), 400);
    }

    #[test]
    fn device_feature_fallback_preserves_useful_capabilities_before_minimal_device() {
        let advertised =
            wgpu::Features::SHADER_F16 | wgpu::Features::SUBGROUP | wgpu::Features::TIMESTAMP_QUERY;
        assert_eq!(
            device_feature_attempts(
                GpuOperation::V5o {
                    private_carry: true,
                    reuse_feature_scratch: true
                },
                advertised,
                true
            ),
            vec![
                advertised,
                wgpu::Features::SHADER_F16 | wgpu::Features::SUBGROUP,
                wgpu::Features::SHADER_F16,
                wgpu::Features::SUBGROUP,
                wgpu::Features::empty(),
            ]
        );
        assert_eq!(
            device_feature_attempts(GpuOperation::Process, advertised, true),
            vec![
                wgpu::Features::SUBGROUP | wgpu::Features::TIMESTAMP_QUERY,
                wgpu::Features::SUBGROUP,
                wgpu::Features::empty(),
            ]
        );
        assert_eq!(
            device_feature_attempts(GpuOperation::Predict, advertised, true),
            vec![
                advertised,
                wgpu::Features::SHADER_F16 | wgpu::Features::SUBGROUP,
                wgpu::Features::SHADER_F16,
            ]
        );
    }

    #[test]
    fn device_feature_fallback_deduplicates_missing_optional_features() {
        assert_eq!(
            device_feature_attempts(
                GpuOperation::V5o {
                    private_carry: true,
                    reuse_feature_scratch: true
                },
                wgpu::Features::SHADER_F16,
                true
            ),
            vec![wgpu::Features::SHADER_F16, wgpu::Features::empty()]
        );
        assert_eq!(
            device_feature_attempts(
                GpuOperation::V5o {
                    private_carry: true,
                    reuse_feature_scratch: true
                },
                wgpu::Features::SHADER_F16,
                false
            ),
            vec![wgpu::Features::empty()]
        );
        assert_eq!(
            device_feature_attempts(GpuOperation::Process, wgpu::Features::empty(), true),
            vec![wgpu::Features::empty()]
        );
    }

    #[test]
    fn operation_capabilities_do_not_require_fp16_for_processing() {
        let mut limits = wgpu::Limits::default();
        limits.max_storage_buffers_per_shader_stage = PROCESS_STORAGE_BUFFERS;
        limits.max_compute_invocations_per_workgroup = 256;
        limits.max_compute_workgroup_size_x = 256;
        limits.max_compute_workgroup_storage_size = PROCESS_WORKGROUP_STORAGE_BYTES;

        assert!(GpuOperation::Process.adapter_supported(wgpu::Features::empty(), &limits));
        assert!(!GpuOperation::Predict.adapter_supported(wgpu::Features::empty(), &limits));
        assert!(GpuOperation::Predict.adapter_supported(wgpu::Features::SHADER_F16, &limits));
    }

    #[test]
    fn operation_capabilities_enforce_storage_binding_counts() {
        let mut limits = wgpu::Limits::default();
        limits.max_compute_invocations_per_workgroup = 256;
        limits.max_compute_workgroup_size_x = 256;
        limits.max_compute_workgroup_storage_size = PROCESS_WORKGROUP_STORAGE_BYTES;
        limits.max_storage_buffers_per_shader_stage = PREDICT_STORAGE_BUFFERS;
        assert!(GpuOperation::Predict.adapter_supported(wgpu::Features::SHADER_F16, &limits));
        assert!(!GpuOperation::Process.adapter_supported(wgpu::Features::SHADER_F16, &limits));
    }

    #[test]
    fn operation_capabilities_enforce_fused_process_workgroup_storage() {
        assert_eq!(PROCESS_WORKGROUP_STORAGE_BYTES, 15_744);
        let mut limits = wgpu::Limits::default();
        limits.max_storage_buffers_per_shader_stage = PROCESS_STORAGE_BUFFERS;
        limits.max_compute_invocations_per_workgroup = 256;
        limits.max_compute_workgroup_size_x = 256;
        limits.max_compute_workgroup_storage_size = PREDICT_WORKGROUP_STORAGE_BYTES;

        assert!(GpuOperation::Predict.adapter_supported(wgpu::Features::SHADER_F16, &limits));
        assert!(!GpuOperation::Process.adapter_supported(wgpu::Features::empty(), &limits));

        limits.max_compute_workgroup_storage_size = PROCESS_WORKGROUP_STORAGE_BYTES - 1;
        assert!(!GpuOperation::Process.adapter_supported(wgpu::Features::empty(), &limits));
        limits.max_compute_workgroup_storage_size = PROCESS_WORKGROUP_STORAGE_BYTES;
        assert!(GpuOperation::Process.adapter_supported(wgpu::Features::empty(), &limits));
    }

    #[test]
    fn v5o_preflight_counts_wide_features_and_all_five_carries() {
        for (private_carry, reuse_feature_scratch) in [false, true]
            .into_iter()
            .flat_map(|private| [false, true].map(move |reuse| (private, reuse)))
        {
            let operation = GpuOperation::V5o {
                private_carry,
                reuse_feature_scratch,
            };
            let mut limits = wgpu::Limits::default();
            limits.max_storage_buffers_per_shader_stage = PREDICT_STORAGE_BUFFERS;
            limits.max_compute_invocations_per_workgroup = 128;
            limits.max_compute_workgroup_size_x = 128;
            limits.max_compute_workgroup_storage_size =
                v5o_workgroup_storage_bytes(private_carry, reuse_feature_scratch);
            assert!(operation.adapter_supported(wgpu::Features::empty(), &limits));
            limits.max_compute_workgroup_storage_size -= 1;
            assert!(!operation.adapter_supported(wgpu::Features::all(), &limits));
            limits.max_compute_workgroup_storage_size += 1;
            limits.max_storage_buffers_per_shader_stage -= 1;
            assert!(!operation.adapter_supported(wgpu::Features::all(), &limits));
            assert_eq!(
                device_feature_attempts(operation, wgpu::Features::SHADER_F16, true),
                vec![wgpu::Features::SHADER_F16, wgpu::Features::empty()]
            );
            assert_eq!(
                device_feature_attempts(operation, wgpu::Features::SHADER_F16, false),
                vec![wgpu::Features::empty()]
            );
        }
    }

    #[test]
    fn out_of_memory_errors_remain_downcastable_for_retry() {
        let error: anyhow::Error = GpuOutOfMemory {
            label: "test".to_owned(),
            detail: "budget exhausted".to_owned(),
        }
        .into();
        assert!(is_gpu_out_of_memory(&error));
        assert!(error.to_string().contains("budget exhausted"));
    }
}
