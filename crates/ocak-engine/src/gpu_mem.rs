//! Free GPU memory of the device ocak actually runs on, for placement decisions.
//!
//! amdgpu's sysfs is the most precise source (it counts every process and, on an APU, GTT too), but it describes an AMD
//! card: with an NVIDIA or Intel GPU selected next to an amdgpu (often integrated) one it would describe the wrong
//! device. Every other GPU gets the driver's own `VK_EXT_memory_budget` figure.

use ocak_sysfs::amdgpu::GpuTelemetry;
use ocak_vk::VkContext;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

const AMD: u32 = 0x1002;

/// amdgpu telemetry of the card `ctx` runs on, only when that is an AMD device.
pub fn amd_telemetry(ctx: &VkContext) -> Option<GpuTelemetry> {
    if ctx.vendor_id() != AMD {
        return None;
    }
    ocak_sysfs::amdgpu::amd_gpu_at(ctx.pci())
        .map(|d| d.telemetry())
        .filter(|t| t.vram_total_bytes > 0)
}

/// Free GPU-usable memory now: the amdgpu figure on AMD (VRAM + GTT clamped by available RAM on an APU), otherwise the
/// driver's memory budget (clamped by available RAM on an integrated GPU, whose heap is system RAM). `None` when neither
/// is known.
pub fn free_vram(ctx: &VkContext) -> Option<u64> {
    if let Some(t) = amd_telemetry(ctx) {
        return Some(t.effective_free_bytes());
    }
    let f = ctx.vram_free()?;
    Some(if ctx.is_integrated() { clamp_to_host(f) } else { f })
}

/// Whether the GPU's memory is system RAM (an AMD APU by the sysfs heuristic, or any integrated GPU).
pub fn is_uma(ctx: &VkContext) -> bool {
    amd_telemetry(ctx).map_or_else(|| ctx.is_integrated(), |t| t.is_apu())
}

/// Windows WDDM caps shared GPU memory at ~50% of physical RAM (capped at 16 GiB; falls back to 8 GiB if total RAM is unknown).
fn windows_wddm_gtt_cap(total_bytes: u64) -> u64 {
    if total_bytes > 0 {
        (total_bytes / 2).min(16u64 << 30)
    } else {
        8u64 << 30
    }
}

/// Resolves free host-visible GPU memory when amdgpu sysfs telemetry is unavailable (Windows, NVIDIA, Intel):
/// takes the minimum of the Vulkan `VK_EXT_memory_budget` non-device-local heap free figure (when reported),
/// the OS ceiling (half of physical RAM under Windows WDDM, 16 GiB elsewhere), and host available RAM.
fn resolve_non_amdgpu_gtt_free(vk_host_free: Option<u64>, total_ram: u64, avail_ram: u64, is_windows: bool) -> u64 {
    let os_cap = if is_windows { windows_wddm_gtt_cap(total_ram) } else { 16u64 << 30 };
    let cap = match vk_host_free {
        Some(f) => f.min(os_cap),
        None => os_cap,
    };
    if avail_ram > 0 {
        cap.min(avail_ram)
    } else {
        cap
    }
}

/// Host memory the driver still lets the GPU use, on a discrete card: amdgpu's free GTT, not clamped by the available
/// RAM. The kernel keeps freed GTT pages in a pool that it does not count as available, so right after a model was
/// unloaded that figure is many GiB too low.
pub fn free_gtt(ctx: &VkContext) -> u64 {
    match amd_telemetry(ctx) {
        Some(t) if t.gtt_total_bytes > 0 => t.gtt_total_bytes.saturating_sub(t.gtt_used_bytes),
        // Elsewhere use the driver's live `VK_EXT_memory_budget` host-heap headroom when available,
        // bounded by the OS ceiling (half of physical RAM on Windows WDDM, 16 GiB elsewhere) and available RAM.
        _ => {
            let hm = ocak_sysfs::amdgpu::host_memory();
            resolve_non_amdgpu_gtt_free(ctx.host_free(), hm.total_bytes, hm.available_bytes, cfg!(windows))
        }
    }
}

/// `free_gtt` clamped by the available RAM.
pub fn free_host_visible(ctx: &VkContext) -> u64 {
    clamp_to_host(free_gtt(ctx))
}

/// More host memory to leave free after `note_device_lost` (MiB).
static EXTRA_HOST_RESERVE_MB: AtomicU64 = AtomicU64::new(0);

/// Host memory that weights leave free on a discrete card (`OCAK_GTT_RESERVE_MB`, or `default_mb`). When other programs
/// take VRAM, the driver moves buffers there; without room for them it refuses the next submission ("Not enough memory
/// for command submission") and the device is lost.
pub fn host_reserve(default_mb: u64) -> u64 {
    let mb = std::env::var("OCAK_GTT_RESERVE_MB").ok().and_then(|v| v.parse::<u64>().ok());
    (mb.unwrap_or(default_mb) + EXTRA_HOST_RESERVE_MB.load(Relaxed)) << 20
}

/// The extra reserve (MiB) after a device loss with `left` bytes of GPU-usable host memory free. With more than 1 GiB
/// left the loss had another cause.
fn extra_after_loss(extra_mb: u64, left: u64) -> u64 {
    if left < 1 << 30 {
        (extra_mb + 1024).min(4096)
    } else {
        extra_mb
    }
}

/// Call before the engine is dropped after a lost device: if host memory for the GPU was nearly used up, the next load
/// leaves 1 GiB more of it free (at most 4). True in that case: the same request has a better chance then.
pub fn note_device_lost() -> bool {
    let tel = crate::amd_gpu_in_use(crate::BackendKind::Vulkan).map(|d| d.telemetry());
    let Some(t) = tel.filter(|t| !t.is_apu() && t.gtt_total_bytes > 0) else {
        return false;
    };
    let left = t.gtt_total_bytes.saturating_sub(t.gtt_used_bytes);
    let before = EXTRA_HOST_RESERVE_MB.load(Relaxed);
    let extra = extra_after_loss(before, left);
    if extra > before {
        EXTRA_HOST_RESERVE_MB.store(extra, Relaxed);
        eprintln!(
            "ocak: only {} MiB of RAM were left for the GPU when it was lost; the next load leaves {extra} MiB more free",
            left >> 20
        );
    }
    extra > before
}

/// `bytes` clamped by the host's available RAM, when known.
pub fn clamp_to_host(bytes: u64) -> u64 {
    match ocak_sysfs::amdgpu::host_memory().available_bytes {
        0 => bytes,
        a => bytes.min(a),
    }
}

/// Whether keeping `bytes` more of parked conversations in host memory leaves enough RAM free (`OCAK_PARK_RESERVE_MB`,
/// default 2048); true when the available RAM is unknown.
pub(crate) fn host_has_room(bytes: u64) -> bool {
    let mb = std::env::var("OCAK_PARK_RESERVE_MB").ok().and_then(|v| v.parse::<u64>().ok());
    let want = bytes + (mb.unwrap_or(2048) << 20);
    let fits = || match ocak_sysfs::amdgpu::own_memory().available_bytes {
        0 => true,
        a => want <= a,
    };
    // Windows does not count the model file's cached pages as available while they are mapped here, so with a model
    // about as large as the RAM nothing would ever be parked.
    fits() || (ocak_gguf::coldread::release_mapped() && fits())
}

#[cfg(test)]
mod tests {
    use super::{extra_after_loss, resolve_non_amdgpu_gtt_free, windows_wddm_gtt_cap};

    #[test]
    fn device_loss_grows_the_reserve_only_when_host_memory_was_short() {
        assert_eq!(extra_after_loss(0, 300 << 20), 1024);
        assert_eq!(extra_after_loss(1024, 0), 2048);
        assert_eq!(extra_after_loss(4096, 0), 4096);
        assert_eq!(extra_after_loss(1024, 3 << 30), 1024);
    }

    #[test]
    fn windows_wddm_gtt_cap_halves_physical_ram_and_caps_at_16_gib() {
        let gib = 1u64 << 30;
        assert_eq!(windows_wddm_gtt_cap(0), 8 * gib);
        assert_eq!(windows_wddm_gtt_cap(8 * gib), 4 * gib);
        assert_eq!(windows_wddm_gtt_cap(16 * gib), 8 * gib);
        assert_eq!(windows_wddm_gtt_cap(32 * gib), 16 * gib);
        assert_eq!(windows_wddm_gtt_cap(64 * gib), 16 * gib);
    }

    #[test]
    fn resolve_non_amdgpu_gtt_free_combines_vk_budget_os_cap_and_avail_ram() {
        let gib = 1u64 << 30;
        // Driver reports tighter live host budget (e.g. external apps took 3 GiB of WDDM shared pool):
        assert_eq!(resolve_non_amdgpu_gtt_free(Some(4 * gib), 16 * gib, 9 * gib, true), 4 * gib);
        // Driver over-reports host budget on 16 GiB Windows: OS WDDM 50% cap protects it.
        assert_eq!(resolve_non_amdgpu_gtt_free(Some(14 * gib), 16 * gib, 10 * gib, true), 8 * gib);
        // Available RAM is tighter than both driver budget and OS cap:
        assert_eq!(resolve_non_amdgpu_gtt_free(Some(7 * gib), 16 * gib, 5 * gib, true), 5 * gib);
        // Extension missing (`None`): falls back to OS cap clamped by available RAM.
        assert_eq!(resolve_non_amdgpu_gtt_free(None, 16 * gib, 10 * gib, true), 8 * gib);
        assert_eq!(resolve_non_amdgpu_gtt_free(None, 32 * gib, 20 * gib, false), 16 * gib);
        // Available RAM unknown (`0`): keeps `min(vk_host_free, os_cap)`.
        assert_eq!(resolve_non_amdgpu_gtt_free(Some(6 * gib), 16 * gib, 0, true), 6 * gib);
    }
}
