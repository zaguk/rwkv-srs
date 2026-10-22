//! Optional shader timings. Host submit/wait counters remain separate.

use anyhow::{Context, Result};
use pyo3::prelude::*;
use pyo3::types::PyDict;

use super::super::gpu_process_scan::{GpuTimestampStage, GpuTimestampTotals};
use super::{BinaryGpuArchitecture, GpuModuleBatch, ProcessStateBatchPlan};

#[derive(Default)]
pub(super) struct ShaderStageProfile {
    execution_calls: u64,
    publication_calls: u64,
    readback_bytes: u64,
    last_mode: &'static str,
    total: GpuTimestampTotals,
    last: GpuTimestampTotals,
}

impl ShaderStageProfile {
    pub(super) fn record_execution(
        &mut self,
        mode: &'static str,
        totals: GpuTimestampTotals,
        bytes: usize,
    ) {
        self.execution_calls += 1;
        self.readback_bytes += bytes as u64;
        self.total.add(&totals);
        self.last = totals;
        self.last_mode = mode;
    }

    pub(super) fn record_publication(&mut self, totals: &GpuTimestampTotals, bytes: usize) {
        self.publication_calls += 1;
        self.readback_bytes += bytes as u64;
        self.total.add(totals);
        self.last.add(totals);
    }

    pub(super) fn pydict(&self, py: Python<'_>) -> PyResult<Py<PyDict>> {
        let result = PyDict::new_bound(py);
        result.set_item("scope", "replay_and_unfused_prediction")?;
        result.set_item("execution_calls", self.execution_calls)?;
        result.set_item("publication_calls", self.publication_calls)?;
        result.set_item("timestamp_readback_bytes", self.readback_bytes)?;
        result.set_item("last_execution_mode", self.last_mode)?;
        for (prefix, totals) in [("total", &self.total), ("last", &self.last)] {
            let times = PyDict::new_bound(py);
            let counts = PyDict::new_bound(py);
            for stage in GpuTimestampStage::ALL {
                times.set_item(stage.label(), totals.nanoseconds[stage as usize])?;
                counts.set_item(stage.label(), totals.pass_counts[stage as usize])?;
            }
            result.set_item(format!("{prefix}_nanoseconds"), times)?;
            result.set_item(format!("{prefix}_pass_counts"), counts)?;
        }
        Ok(result.unbind())
    }

    #[cfg(test)]
    pub(super) fn measured(&self) -> (u64, u64, &GpuTimestampTotals) {
        (self.execution_calls, self.publication_calls, &self.last)
    }
}

/// Exactly count the compute passes before allocating a query set. This is
/// called only when profiling is enabled; the default does not walk the plan.
pub(super) fn execution_segments(
    architecture: BinaryGpuArchitecture,
    layer_counts: [usize; 5],
    modules: &[GpuModuleBatch],
    resident: Option<&ProcessStateBatchPlan>,
    scan: bool,
    has_outputs: bool,
) -> Result<usize> {
    let mut count = 1 + usize::from(has_outputs); // features and optional head
    if let Some(resident) = resident {
        count += modules.len(); // finite-state validation
        for module in &resident.modules {
            count += usize::from(
                module.host_buffer.is_some()
                    && module.host_transfer_buffer.is_some()
                    && !module.plan.host_transfers.is_empty(),
            );
            count += module
                .shards
                .iter()
                .filter(|shard| shard.gather_count > 0)
                .count();
        }
    }
    if scan {
        for (module, layers) in architecture.scan_layer_schedule(layer_counts) {
            let plan = &modules
                .get(module)
                .context("GPU timestamp module is missing")?
                .scan
                .as_ref()
                .context("GPU timestamp scan plan is missing")?
                .plan;
            count = count
                .checked_add(scan_segments(
                    layers.len(),
                    plan.max_transform_run,
                    !plan.transform_metadata.is_empty(),
                )?)
                .context("GPU timestamp pass count overflow")?;
        }
    } else {
        count += architecture.layer_schedule(layer_counts).len();
    }
    Ok(count)
}

fn scan_segments(layers: usize, max_transform_run: usize, has_transforms: bool) -> Result<usize> {
    let scan_levels = if max_transform_run <= 1 {
        0
    } else {
        (usize::BITS - (max_transform_run - 1).leading_zeros()) as usize
    };
    layers
        .checked_mul(4 + usize::from(has_transforms) + scan_levels)
        .and_then(|passes| passes.checked_add(2)) // topology gather/scatter
        .context("GPU timestamp scan pass count overflow")
}

pub(super) fn publication_segments(plan: &ProcessStateBatchPlan) -> usize {
    plan.modules
        .iter()
        .flat_map(|module| &module.shards)
        .filter(|shard| shard.transfer_count > 0)
        .count()
}

/// The timing tail must be u64-aligned, unlike the ordinary probability and
/// validation payload. With no timestamps preserve the original byte layout.
pub(super) fn readback_layout(payload: usize, timestamps: usize) -> Result<(usize, usize)> {
    if timestamps == 0 {
        return Ok((payload, payload.max(4)));
    }
    let offset = payload
        .checked_add(7)
        .context("GPU timestamp alignment overflow")?
        & !7;
    let total = offset
        .checked_add(timestamps)
        .context("GPU timestamp readback size overflow")?;
    Ok((offset, total))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn scan_pass_counts_cover_non_power_of_two_runs_and_interleaving() {
        for (run, levels) in [(0, 0), (1, 0), (2, 1), (3, 2), (4, 2), (5, 3)] {
            for transforms in [false, true] {
                assert_eq!(
                    scan_segments(3, run, transforms).unwrap(),
                    2 + 3 * (4 + usize::from(transforms) + levels)
                );
            }
        }
        assert_eq!(scan_segments(0, 1, false).unwrap(), 2);
        assert!(scan_segments(usize::MAX, 4, true).is_err());
        // V5o's 16 interleaved layers each gather/scatter; binary model groups 5 modules.
        assert_eq!(16 * scan_segments(1, 1, false).unwrap(), 96);
        assert_eq!(
            [3, 4, 2, 3, 4]
                .into_iter()
                .map(|n| scan_segments(n, 1, false).unwrap())
                .sum::<usize>(),
            74
        );
    }

    #[test]
    fn timestamp_tail_alignment_preserves_the_disabled_layout() {
        for payload in 0..32 {
            assert_eq!(
                readback_layout(payload, 0).unwrap(),
                (payload, payload.max(4))
            );
            let (offset, total) = readback_layout(payload, 16).unwrap();
            assert_eq!(offset % 8, 0);
            assert!(offset >= payload && offset - payload < 8);
            assert_eq!(total, offset + 16);
        }
        assert!(readback_layout(usize::MAX, 16).is_err());
        assert!(readback_layout(usize::MAX - 7, 16).is_err());
    }
}
