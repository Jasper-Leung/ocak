//! Runtime-loaded NVIDIA NVML telemetry (`nvml.dll` on Windows, `libnvidia-ml.so.1` on Linux).
//!
//! No build-time CUDA/NVML SDK dependency: the driver's library is opened on demand via `libloading`
//! and kept alive for the process lifetime so opaque `nvmlDevice_t` handles remain valid.

use crate::GpuTelemetry;
use std::ffi::{c_char, c_uint, c_void};
use std::sync::OnceLock;

const NVML_SUCCESS: c_uint = 0;
const NVML_TEMPERATURE_GPU: c_uint = 0;
const NVML_DEVICE_NAME_BUFFER_SIZE: usize = 96;

#[repr(C)]
#[derive(Default)]
struct NvmlMemory {
    total: u64,
    free: u64,
    used: u64,
}

#[repr(C)]
#[derive(Default)]
struct NvmlUtilization {
    gpu: c_uint,
    memory: c_uint,
}

type FnInit = unsafe extern "C" fn() -> c_uint;
type FnGetCount = unsafe extern "C" fn(*mut c_uint) -> c_uint;
type FnGetHandle = unsafe extern "C" fn(c_uint, *mut *mut c_void) -> c_uint;
type FnGetName = unsafe extern "C" fn(*mut c_void, *mut c_char, c_uint) -> c_uint;
type FnGetMemory = unsafe extern "C" fn(*mut c_void, *mut NvmlMemory) -> c_uint;
type FnGetUtil = unsafe extern "C" fn(*mut c_void, *mut NvmlUtilization) -> c_uint;
type FnGetTemp = unsafe extern "C" fn(*mut c_void, c_uint, *mut c_uint) -> c_uint;
type FnGetPower = unsafe extern "C" fn(*mut c_void, *mut c_uint) -> c_uint;

struct NvmlLib {
    // Kept alive forever inside `NVML` so loaded function pointers and device handles remain valid.
    _lib: libloading::Library,
    get_count: FnGetCount,
    get_handle: FnGetHandle,
    get_name: FnGetName,
    get_memory: FnGetMemory,
    get_util: FnGetUtil,
    get_temp: FnGetTemp,
    get_power: Option<FnGetPower>,
}

/// SAFETY: Caller must ensure the library remains loaded for the lifetime of the returned function pointer.
unsafe fn load_sym<T: Copy>(lib: &libloading::Library, primary: &[u8], fallback: Option<&[u8]>) -> Option<T> {
    lib.get::<T>(primary)
        .ok()
        .map(|s| *s)
        .or_else(|| fallback.and_then(|f| lib.get::<T>(f).ok().map(|s| *s)))
}

fn library_candidates() -> &'static [&'static str] {
    #[cfg(windows)]
    {
        &["nvml.dll", r"C:\Program Files\NVIDIA Corporation\NVSMI\nvml.dll"]
    }
    #[cfg(target_os = "linux")]
    {
        &["libnvidia-ml.so.1", "libnvidia-ml.so"]
    }
    #[cfg(not(any(windows, target_os = "linux")))]
    {
        &[]
    }
}

fn load_nvml() -> Option<NvmlLib> {
    let mut lib = None;
    for path in library_candidates() {
        // SAFETY: loading the system-installed NVIDIA management library by canonical name/path.
        if let Ok(loaded) = unsafe { libloading::Library::new(*path) } {
            lib = Some(loaded);
            break;
        }
    }
    let lib = lib?;
    // SAFETY: symbol signatures match NVML's public C ABI; `_lib` is stored inside `NvmlLib` and kept alive forever.
    unsafe {
        let init: FnInit = load_sym(&lib, b"nvmlInit_v2\0", Some(b"nvmlInit\0"))?;
        let get_count: FnGetCount = load_sym(&lib, b"nvmlDeviceGetCount_v2\0", Some(b"nvmlDeviceGetCount\0"))?;
        let get_handle: FnGetHandle = load_sym(&lib, b"nvmlDeviceGetHandleByIndex_v2\0", Some(b"nvmlDeviceGetHandleByIndex\0"))?;
        let get_name: FnGetName = load_sym(&lib, b"nvmlDeviceGetName\0", None)?;
        let get_memory: FnGetMemory = load_sym(&lib, b"nvmlDeviceGetMemoryInfo\0", None)?;
        let get_util: FnGetUtil = load_sym(&lib, b"nvmlDeviceGetUtilizationRates\0", None)?;
        let get_temp: FnGetTemp = load_sym(&lib, b"nvmlDeviceGetTemperature\0", None)?;
        let get_power: Option<FnGetPower> = load_sym(&lib, b"nvmlDeviceGetPowerUsage\0", None);
        if init() != NVML_SUCCESS {
            return None;
        }
        Some(NvmlLib {
            _lib: lib,
            get_count,
            get_handle,
            get_name,
            get_memory,
            get_util,
            get_temp,
            get_power,
        })
    }
}

fn nvml() -> Option<&'static NvmlLib> {
    static NVML: OnceLock<Option<NvmlLib>> = OnceLock::new();
    NVML.get_or_init(load_nvml).as_ref()
}

/// Handle to an NVIDIA GPU discovered via NVML.
#[derive(Debug, Clone)]
pub struct NvidiaGpu {
    pub index: u32,
    pub name: String,
    // Stored as `usize` so `NvidiaGpu` is `Send + Sync`.
    handle: usize,
}

/// Picks the best matching NVIDIA GPU index from `(nvml_index, name, total_vram_bytes)`.
/// Prefers exact case-insensitive name match, then substring match, then largest VRAM.
fn pick_nvidia_index(devs: &[(u32, String, u64)], preferred: Option<&str>) -> Option<usize> {
    if devs.is_empty() {
        return None;
    }
    if let Some(want) = preferred.map(str::trim).filter(|s| !s.is_empty()) {
        let want_lc = want.to_ascii_lowercase();
        if let Some(i) = devs.iter().position(|(_, name, _)| name.to_ascii_lowercase() == want_lc) {
            return Some(i);
        }
        if let Some(i) = devs.iter().position(|(_, name, _)| {
            let n = name.to_ascii_lowercase();
            n.contains(&want_lc) || want_lc.contains(&n)
        }) {
            return Some(i);
        }
    }
    let mut best = 0usize;
    for (i, (_, _, total)) in devs.iter().enumerate().skip(1) {
        if *total > devs[best].2 {
            best = i;
        }
    }
    Some(best)
}

/// Discovers an NVIDIA GPU through NVML, preferring a name match for `preferred_name` (when given)
/// or else the device with the most VRAM.
pub fn discover_nvidia_gpu(preferred_name: Option<&str>) -> Option<NvidiaGpu> {
    let lib = nvml()?;
    let mut count = 0u32;
    // SAFETY: `count` is a valid out-pointer.
    if unsafe { (lib.get_count)(&mut count) } != NVML_SUCCESS || count == 0 {
        return None;
    }
    let mut found: Vec<(u32, String, u64, usize)> = Vec::new();
    for idx in 0..count {
        let mut handle: *mut c_void = std::ptr::null_mut();
        // SAFETY: `handle` is a valid out-pointer; `idx < count`.
        if unsafe { (lib.get_handle)(idx, &mut handle) } != NVML_SUCCESS || handle.is_null() {
            continue;
        }
        let mut name_buf = [0u8; NVML_DEVICE_NAME_BUFFER_SIZE];
        // SAFETY: `name_buf` is writable for `NVML_DEVICE_NAME_BUFFER_SIZE` bytes.
        let name = if unsafe { (lib.get_name)(handle, name_buf.as_mut_ptr() as *mut c_char, name_buf.len() as c_uint) } == NVML_SUCCESS {
            let end = name_buf.iter().position(|&b| b == 0).unwrap_or(name_buf.len());
            String::from_utf8_lossy(&name_buf[..end]).into_owned()
        } else {
            format!("NVIDIA GPU {idx}")
        };
        let mut mem = NvmlMemory::default();
        // SAFETY: `mem` is a valid out-pointer matching `nvmlMemory_t`.
        let total = if unsafe { (lib.get_memory)(handle, &mut mem) } == NVML_SUCCESS {
            mem.total
        } else {
            0
        };
        found.push((idx, name, total, handle as usize));
    }
    let summary: Vec<(u32, String, u64)> = found.iter().map(|(i, n, t, _)| (*i, n.clone(), *t)).collect();
    let pick = pick_nvidia_index(&summary, preferred_name)?;
    let (index, name, _, handle) = found.swap_remove(pick);
    Some(NvidiaGpu { index, name, handle })
}

impl NvidiaGpu {
    /// Reads live VRAM, utilization, temperature, and power draw from NVML.
    /// Leaves `gtt_total_bytes` / `gtt_used_bytes` at 0 so `is_apu()` is always `false`.
    pub fn telemetry(&self) -> GpuTelemetry {
        let Some(lib) = nvml() else {
            return GpuTelemetry::default();
        };
        let handle = self.handle as *mut c_void;
        let mut mem = NvmlMemory::default();
        // SAFETY: `handle` came from the singleton `NVML` instance; `mem` is a valid out-pointer.
        let (vram_total_bytes, vram_used_bytes) = if unsafe { (lib.get_memory)(handle, &mut mem) } == NVML_SUCCESS {
            (mem.total, mem.used)
        } else {
            (0, 0)
        };
        let mut util = NvmlUtilization::default();
        // SAFETY: `util` is a valid out-pointer matching `nvmlUtilization_t`.
        let gpu_busy_percent = if unsafe { (lib.get_util)(handle, &mut util) } == NVML_SUCCESS {
            util.gpu.min(100) as u8
        } else {
            0
        };
        let mut temp_c = 0u32;
        // SAFETY: `temp_c` is a valid out-pointer.
        let temp_celsius = if unsafe { (lib.get_temp)(handle, NVML_TEMPERATURE_GPU, &mut temp_c) } == NVML_SUCCESS {
            temp_c as f64
        } else {
            0.0
        };
        let power_watts = match lib.get_power {
            Some(get_power) => {
                let mut mw = 0u32;
                // SAFETY: `mw` is a valid out-pointer; NVML reports milliwatts.
                if unsafe { get_power(handle, &mut mw) } == NVML_SUCCESS {
                    mw as f64 / 1000.0
                } else {
                    0.0
                }
            }
            None => 0.0,
        };
        GpuTelemetry {
            vram_total_bytes,
            vram_used_bytes,
            gtt_total_bytes: 0,
            gtt_used_bytes: 0,
            gpu_busy_percent,
            power_watts,
            temp_celsius,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pick_nvidia_prefers_exact_then_substring_then_largest_vram() {
        let gib = 1u64 << 30;
        let devs = vec![
            (0, "NVIDIA GeForce GTX 750 Ti".to_string(), 2 * gib),
            (1, "NVIDIA GeForce RTX 4060".to_string(), 8 * gib),
            (2, "NVIDIA GeForce RTX 4060 Ti".to_string(), 16 * gib),
        ];
        // Exact match wins over shorter/larger entries.
        assert_eq!(pick_nvidia_index(&devs, Some("nvidia geforce rtx 4060")), Some(1));
        // Substring match wins over largest VRAM when exact match is absent.
        assert_eq!(pick_nvidia_index(&devs, Some("GTX 750 Ti")), Some(0));
        // No preference (or unmatched name) falls back to largest VRAM.
        assert_eq!(pick_nvidia_index(&devs, None), Some(2));
        assert_eq!(pick_nvidia_index(&devs, Some("AMD Radeon")), Some(2));
        assert_eq!(pick_nvidia_index(&[], None), None);
    }

    #[test]
    fn nvml_telemetry_when_driver_present() {
        if let Some(gpu) = discover_nvidia_gpu(None) {
            let t = gpu.telemetry();
            eprintln!(
                "nvml: {} | VRAM {:.2}/{:.2} GiB | {:.2} W | {:.1} C | {}%",
                gpu.name,
                t.vram_used_bytes as f64 / (1u64 << 30) as f64,
                t.vram_total_bytes as f64 / (1u64 << 30) as f64,
                t.power_watts,
                t.temp_celsius,
                t.gpu_busy_percent
            );
            assert!(t.vram_total_bytes > 0);
            assert!(t.gpu_busy_percent <= 100);
            assert!(!t.is_apu());
        } else {
            eprintln!("nvml: no NVIDIA driver detected, skipping live telemetry check");
        }
    }
}
