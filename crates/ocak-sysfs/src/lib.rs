//! Hardware telemetry (amdgpu sysfs, NVIDIA NVML, memory, CPU features) and
//! the VRAM/power residency governor.
pub mod amdgpu;
pub mod governor;
pub mod nvml;
pub use amdgpu::{cpu_info, discover_amd_gpu, host_memory, on_battery, physical_cores, CpuInfo, GpuDevice, GpuTelemetry, HostMemory};
pub use governor::{Admission, ModelResidencyState, ResidentModel, VramBudgetConfig, VramGovernor};
pub use nvml::{discover_nvidia_gpu, NvidiaGpu};
