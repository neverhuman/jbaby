//! GPU telemetry via NVML, **co-tenant aware**.
//!
//! Rust port of `python/callbacks/gpu_telemetry.py`. On this box the single RTX 3090 is shared
//! with the user's `jmcp-talk` services, so we report a per-process memory breakdown and flag
//! which rows belong to our own process (`is_ours`). Generalizes to N GPUs.
//!
//! Optional device metrics (utilization/temperature/power) are modeled as explicit `Option`
//! states (None when the device does not report them) rather than defaulted-to-zero fallbacks.

use anyhow::Result;
use nvml_wrapper::enum_wrappers::device::TemperatureSensor;
use nvml_wrapper::enums::device::UsedGpuMemory;
use nvml_wrapper::Nvml;
use serde::Serialize;

#[derive(Serialize, Debug, Clone)]
pub struct ProcMem {
    pub pid: u32,
    pub name: String,
    pub mem_mb: f64,
    pub is_ours: bool,
}

#[derive(Serialize, Debug, Clone)]
pub struct GpuSnapshot {
    pub gpu_index: u32,
    pub name: String,
    pub total_mem_mb: f64,
    pub mem_used_mb: f64,
    pub mem_free_mb: f64,
    pub util_pct: Option<u32>,
    pub temp_c: Option<u32>,
    pub power_w: Option<f64>,
    pub ours_mem_mb: f64,
    pub procs: Vec<ProcMem>,
}

fn proc_name(pid: u32) -> String {
    match std::fs::read_to_string(format!("/proc/{pid}/comm")) {
        Ok(s) => s.trim().to_string(),
        Err(_) => format!("pid:{pid}"),
    }
}

/// One snapshot across all GPUs. `our_pid` flags the training/inference process's rows.
pub fn snapshot(our_pid: u32) -> Result<Vec<GpuSnapshot>> {
    let nvml = Nvml::init()?;
    let count = nvml.device_count()?;
    let mut out = Vec::with_capacity(count as usize);
    for i in 0..count {
        let dev = nvml.device_by_index(i)?;
        let mem = dev.memory_info()?;

        let mut procs = Vec::new();
        let mut ours = 0.0;
        for p in dev.running_compute_processes()? {
            let mem_mb = match p.used_gpu_memory {
                UsedGpuMemory::Used(bytes) => bytes as f64 / 1e6,
                UsedGpuMemory::Unavailable => 0.0,
            };
            let is_ours = p.pid == our_pid;
            if is_ours {
                ours += mem_mb;
            }
            procs.push(ProcMem { pid: p.pid, name: proc_name(p.pid), mem_mb, is_ours });
        }

        out.push(GpuSnapshot {
            gpu_index: i,
            name: dev.name()?,
            total_mem_mb: mem.total as f64 / 1e6,
            mem_used_mb: mem.used as f64 / 1e6,
            mem_free_mb: mem.free as f64 / 1e6,
            util_pct: dev.utilization_rates().ok().map(|u| u.gpu),
            temp_c: dev.temperature(TemperatureSensor::Gpu).ok(),
            power_w: dev.power_usage().ok().map(|mw| mw as f64 / 1000.0),
            ours_mem_mb: ours,
            procs,
        });
    }
    Ok(out)
}
