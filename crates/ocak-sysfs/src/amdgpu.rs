use serde::Serialize;
use std::fs;
use std::path::{Path, PathBuf};

#[derive(Debug, Clone, Serialize)]
pub struct GpuDevice {
    pub card: String,
    pub device_path: PathBuf,
    pub vendor_id: u32,
    pub device_id: u32,
    pub hwmon_path: Option<PathBuf>,
}

#[derive(Debug, Clone, Copy, Default, Serialize)]
pub struct GpuTelemetry {
    pub vram_total_bytes: u64,
    pub vram_used_bytes: u64,
    pub gtt_total_bytes: u64,
    pub gtt_used_bytes: u64,
    pub gpu_busy_percent: u8,
    pub power_watts: f64,
    pub temp_celsius: f64,
}

/// `OCAK_GPU_KIND=apu|discrete` (read once): forces the APU / discrete decision of [`GpuTelemetry::is_apu`].
fn gpu_kind_override() -> Option<bool> {
    static V: std::sync::OnceLock<Option<bool>> = std::sync::OnceLock::new();
    *V.get_or_init(
        || match std::env::var("OCAK_GPU_KIND").ok().map(|v| v.to_ascii_lowercase()).as_deref() {
            Some("apu") | Some("integrated") => Some(true),
            Some("discrete") | Some("dgpu") => Some(false),
            _ => None,
        },
    )
}

impl GpuTelemetry {
    /// True when this AMD GPU is an integrated APU with a small BIOS UMA carve-out (<= 2 GiB)
    /// backed by a larger unified GTT pool in system RAM. Discrete Vulkan 1.3 AMD GPUs have at
    /// least 4 GiB of dedicated VRAM, so they return false.
    ///
    /// sysfs has no integrated-GPU flag, so this is a size heuristic; a discrete card with 2 GiB of VRAM or less (and a
    /// bigger GTT) would be taken for an APU. `OCAK_GPU_KIND=apu|discrete` overrides it either way.
    pub fn is_apu(&self) -> bool {
        self.is_apu_with(gpu_kind_override())
    }

    /// [`Self::is_apu`] with the override passed in (`Some(true)` forces an APU, `Some(false)` a discrete card).
    pub fn is_apu_with(&self, forced: Option<bool>) -> bool {
        const APU_CARVEOUT_MAX: u64 = 2 << 30;
        if self.vram_total_bytes == 0 {
            return false;
        }
        forced.unwrap_or(self.vram_total_bytes <= APU_CARVEOUT_MAX && self.gtt_total_bytes > self.vram_total_bytes)
    }

    /// Total GPU-usable memory: dedicated VRAM on discrete cards, or VRAM + GTT on an APU.
    pub fn effective_total_bytes(&self) -> u64 {
        if self.is_apu() {
            self.vram_total_bytes.saturating_add(self.gtt_total_bytes)
        } else {
            self.vram_total_bytes
        }
    }

    /// Currently used GPU memory matching [`Self::effective_total_bytes`].
    pub fn effective_used_bytes(&self) -> u64 {
        if self.is_apu() {
            self.vram_used_bytes.saturating_add(self.gtt_used_bytes)
        } else {
            self.vram_used_bytes
        }
    }

    /// Free GPU-usable memory, clamped on APUs by available host RAM (`host_available_bytes`) so
    /// raising `ttm.pages_limit` cannot overcommit memory already held by other processes.
    pub fn effective_free_bytes_with_host(&self, host_available_bytes: u64) -> u64 {
        if self.is_apu() {
            let vram_free = self.vram_total_bytes.saturating_sub(self.vram_used_bytes);
            let gtt_free = self.gtt_total_bytes.saturating_sub(self.gtt_used_bytes);
            let unified_free = vram_free.saturating_add(gtt_free);
            if host_available_bytes > 0 {
                unified_free.min(host_available_bytes)
            } else {
                unified_free
            }
        } else {
            self.vram_total_bytes.saturating_sub(self.vram_used_bytes)
        }
    }

    /// Free GPU-usable memory, reading `/proc/meminfo` when on an APU to clamp against available
    /// system RAM.
    pub fn effective_free_bytes(&self) -> u64 {
        if self.is_apu() {
            self.effective_free_bytes_with_host(host_memory().available_bytes)
        } else {
            self.vram_total_bytes.saturating_sub(self.vram_used_bytes)
        }
    }
}

#[derive(Debug, Clone, Copy, Default, Serialize)]
pub struct HostMemory {
    pub total_bytes: u64,
    pub available_bytes: u64,
}

#[derive(Debug, Clone, Copy, Serialize)]
pub struct CpuInfo {
    pub avx2: bool,
    pub fma: bool,
    pub f16c: bool,
    pub logical_cpus: usize,
}

/// Physical CPU cores (Linux and Windows), counting each set of SMT siblings once.
#[cfg(windows)]
pub fn physical_cores() -> Option<usize> {
    const RELATION_PROCESSOR_CORE: u32 = 0;
    extern "system" {
        fn GetLogicalProcessorInformationEx(relationship: u32, buffer: *mut u8, returned_length: *mut u32) -> i32;
    }
    let mut len = 0u32;
    // SAFETY: passing null with `len = 0` queries the required buffer size.
    unsafe {
        GetLogicalProcessorInformationEx(RELATION_PROCESSOR_CORE, std::ptr::null_mut(), &mut len);
    }
    if len == 0 {
        return None;
    }
    let mut aligned = vec![0u64; (len as usize).div_ceil(8)];
    // SAFETY: `aligned` is 8-byte aligned and at least `len` bytes long.
    let ok = unsafe { GetLogicalProcessorInformationEx(RELATION_PROCESSOR_CORE, aligned.as_mut_ptr() as *mut u8, &mut len) };
    if ok == 0 {
        return None;
    }
    // SAFETY: `len` bytes were initialized by `GetLogicalProcessorInformationEx` within `aligned`.
    let buf = unsafe { std::slice::from_raw_parts(aligned.as_ptr() as *const u8, len as usize) };
    let mut cores = 0usize;
    let mut offset = 0usize;
    while offset + 8 <= buf.len() {
        let rel = u32::from_ne_bytes(buf[offset..offset + 4].try_into().ok()?);
        let size = u32::from_ne_bytes(buf[offset + 4..offset + 8].try_into().ok()?) as usize;
        if size < 8 || offset + size > buf.len() {
            break;
        }
        if rel == RELATION_PROCESSOR_CORE {
            cores += 1;
        }
        offset += size;
    }
    (cores > 0).then_some(cores)
}

/// Physical CPU cores (Linux and Windows), counting each set of SMT siblings once.
#[cfg(not(windows))]
pub fn physical_cores() -> Option<usize> {
    let mut cores = std::collections::HashSet::new();
    for e in fs::read_dir("/sys/devices/system/cpu").ok()?.flatten() {
        if let Some(l) = read_trim(e.path().join("topology/thread_siblings_list")) {
            cores.insert(l);
        }
    }
    (!cores.is_empty()).then_some(cores.len())
}

fn read_trim(p: impl AsRef<Path>) -> Option<String> {
    fs::read_to_string(p).ok().map(|s| s.trim().to_string())
}

fn read_u64(p: impl AsRef<Path>) -> Option<u64> {
    read_trim(p).and_then(|s| s.parse().ok())
}

fn read_hex(p: impl AsRef<Path>) -> Option<u32> {
    read_trim(p).and_then(|s| u32::from_str_radix(s.trim_start_matches("0x"), 16).ok())
}

/// Finds the AMD (vendor 0x1002) DRM card with the most VRAM. Never hardcodes `card1`. With an AMD integrated GPU next
/// to a discrete one the integrated card can enumerate first; its small carve-out would then pass for the free VRAM of
/// the card Vulkan runs on (Vulkan prefers the discrete GPU).
pub fn discover_amd_gpu() -> Option<GpuDevice> {
    discover_amd_gpu_in(Path::new("/sys/class/drm"))
}

pub fn discover_amd_gpu_in(root: &Path) -> Option<GpuDevice> {
    most_vram(amd_gpus_in(root))
}

/// The AMD card at PCI address `pci` ("0000:0d:00.0"), for machines with several of them. With only one AMD card, or
/// when the address is not known, the same as [`discover_amd_gpu`]. `None` when several cards are there and none of
/// them has this address: the figures of another card would be wrong.
pub fn amd_gpu_at(pci: Option<&str>) -> Option<GpuDevice> {
    amd_gpu_at_in(Path::new("/sys/class/drm"), pci)
}

pub fn amd_gpu_at_in(root: &Path, pci: Option<&str>) -> Option<GpuDevice> {
    let mut cards = amd_gpus_in(root);
    let Some(pci) = pci.filter(|_| cards.len() > 1) else {
        return most_vram(cards);
    };
    let addresses: Vec<_> = cards.iter().map(|(_, c)| c.pci_address()).collect();
    match addresses
        .iter()
        .position(|a| a.as_deref().is_some_and(|a| a.eq_ignore_ascii_case(pci)))
    {
        Some(i) => Some(cards.swap_remove(i).1),
        None if addresses.iter().all(|a| a.is_some()) => None,
        None => most_vram(cards),
    }
}

/// How many AMD cards the kernel lists.
pub fn amd_gpu_count() -> usize {
    amd_gpus_in(Path::new("/sys/class/drm")).len()
}

/// The first of the cards with the most VRAM.
fn most_vram(cards: Vec<(u64, GpuDevice)>) -> Option<GpuDevice> {
    cards.into_iter().rev().max_by_key(|(total, _)| *total).map(|(_, c)| c)
}

/// All AMD cards with their VRAM size, in card order.
fn amd_gpus_in(root: &Path) -> Vec<(u64, GpuDevice)> {
    let Ok(dir) = fs::read_dir(root) else {
        return Vec::new();
    };
    let mut cards: Vec<_> = dir
        .filter_map(|e| e.ok())
        .map(|e| e.file_name().to_string_lossy().to_string())
        .filter(|n| n.starts_with("card") && n.len() > 4 && n[4..].chars().all(|c| c.is_ascii_digit()))
        .collect();
    // Numeric order (card2 before card10), so ties keep the lowest card.
    cards.sort_by_key(|n| n[4..].parse::<u64>().unwrap_or(u64::MAX));
    let mut found = Vec::new();
    for card in cards {
        let dev = root.join(&card).join("device");
        if read_hex(dev.join("vendor")) != Some(0x1002) {
            continue;
        }
        let Some(total) = read_u64(dev.join("mem_info_vram_total")) else {
            continue;
        };
        let hwmon_path = fs::read_dir(dev.join("hwmon"))
            .ok()
            .and_then(|rd| rd.filter_map(|e| e.ok()).map(|e| e.path()).min());
        let gpu = GpuDevice {
            device_id: read_hex(dev.join("device")).unwrap_or(0),
            vendor_id: 0x1002,
            card,
            device_path: dev,
            hwmon_path,
        };
        found.push((total, gpu));
    }
    found
}

impl GpuDevice {
    /// PCI address as the kernel writes it ("0000:0d:00.0").
    pub fn pci_address(&self) -> Option<String> {
        let uevent = read_trim(self.device_path.join("uevent"))?;
        uevent.lines().find_map(|l| l.strip_prefix("PCI_SLOT_NAME=")).map(str::to_string)
    }

    pub fn telemetry(&self) -> GpuTelemetry {
        let d = &self.device_path;
        let (mut power, mut temp) = (0.0, 0.0);
        if let Some(h) = &self.hwmon_path {
            power = read_u64(h.join("power1_average"))
                .or_else(|| read_u64(h.join("power1_input")))
                .unwrap_or(0) as f64
                / 1_000_000.0;
            temp = read_u64(h.join("temp1_input")).unwrap_or(0) as f64 / 1000.0;
        }
        GpuTelemetry {
            vram_total_bytes: read_u64(d.join("mem_info_vram_total")).unwrap_or(0),
            vram_used_bytes: read_u64(d.join("mem_info_vram_used")).unwrap_or(0),
            gtt_total_bytes: read_u64(d.join("mem_info_gtt_total")).unwrap_or(0),
            gtt_used_bytes: read_u64(d.join("mem_info_gtt_used")).unwrap_or(0),
            gpu_busy_percent: read_u64(d.join("gpu_busy_percent")).unwrap_or(0).min(100) as u8,
            power_watts: power,
            temp_celsius: temp,
        }
    }
}

/// Memory the GPU driver keeps for reuse after a model is unloaded (`GPUReclaim`, recent kernels) counts as available:
/// the next model's host buffers come out of it, and the kernel takes it back under pressure. `MemAvailable` leaves it out.
pub fn parse_meminfo(text: &str) -> HostMemory {
    let mut m = HostMemory::default();
    let mut gpu_pool = 0u64;
    for line in text.lines() {
        let mut it = line.split_whitespace();
        match (it.next(), it.next().and_then(|v| v.parse::<u64>().ok())) {
            (Some("MemTotal:"), Some(kb)) => m.total_bytes = kb.saturating_mul(1024),
            (Some("MemAvailable:"), Some(kb)) => m.available_bytes = kb.saturating_mul(1024),
            (Some("GPUReclaim:"), Some(kb)) => gpu_pool = kb.saturating_mul(1024),
            _ => {}
        }
    }
    if m.available_bytes > 0 {
        m.available_bytes = m.available_bytes.saturating_add(gpu_pool).min(m.total_bytes.max(m.available_bytes));
    }
    m
}

#[cfg(windows)]
pub fn host_memory() -> HostMemory {
    #[repr(C)]
    struct MemoryStatusEx {
        length: u32,
        memory_load: u32,
        total_phys: u64,
        avail_phys: u64,
        total_page_file: u64,
        avail_page_file: u64,
        total_virtual: u64,
        avail_virtual: u64,
        avail_extended_virtual: u64,
    }
    extern "system" {
        fn GlobalMemoryStatusEx(buf: *mut MemoryStatusEx) -> i32;
    }
    let mut st = MemoryStatusEx {
        length: std::mem::size_of::<MemoryStatusEx>() as u32,
        memory_load: 0,
        total_phys: 0,
        avail_phys: 0,
        total_page_file: 0,
        avail_page_file: 0,
        total_virtual: 0,
        avail_virtual: 0,
        avail_extended_virtual: 0,
    };
    // SAFETY: `st` is a correctly sized, initialised MEMORYSTATUSEX with `length` set.
    if unsafe { GlobalMemoryStatusEx(&mut st) } == 0 {
        return HostMemory::default();
    }
    HostMemory {
        total_bytes: st.total_phys,
        available_bytes: st.avail_phys,
    }
}

#[cfg(not(windows))]
pub fn host_memory() -> HostMemory {
    fs::read_to_string("/proc/meminfo").map(|t| parse_meminfo(&t)).unwrap_or_default()
}

/// A control group around this process that limits its memory (Docker's `--memory`, systemd's `MemoryMax=`).
#[cfg(target_os = "linux")]
struct GroupLimit {
    dir: PathBuf,
    /// Names of the limit, usage and file cache counters, which differ between cgroup v1 and v2.
    names: [&'static str; 4],
}

#[cfg(target_os = "linux")]
const GROUP_V2: [&str; 4] = ["memory.max", "memory.current", "inactive_file", "active_file"];
#[cfg(target_os = "linux")]
const GROUP_V1: [&str; 4] = [
    "memory.limit_in_bytes",
    "memory.usage_in_bytes",
    "total_inactive_file",
    "total_active_file",
];

#[cfg(target_os = "linux")]
impl GroupLimit {
    /// What the limit leaves, `None` without one. The file cache counts as used but makes room when needed.
    fn memory(&self) -> Option<HostMemory> {
        let [limit, used, inactive, active] = self.names;
        // "max", or a number near 2^63 in v1, means no limit.
        let limit = read_u64(self.dir.join(limit)).filter(|&l| l < 1 << 60)?;
        let used = read_u64(self.dir.join(used))?;
        let stat = fs::read_to_string(self.dir.join("memory.stat")).unwrap_or_default();
        let cache: u64 = stat
            .lines()
            .filter_map(|l| l.split_once(' '))
            .filter(|(k, _)| [inactive, active].contains(k))
            .filter_map(|(_, v)| v.trim().parse::<u64>().ok())
            .sum();
        Some(HostMemory {
            total_bytes: limit,
            available_bytes: limit.saturating_sub(used.saturating_sub(cache)),
        })
    }
}

/// The limited groups of a process with this `/proc/self/cgroup`, from its own group up to the root. In a container the
/// root of `mount` is often the process's own group, whatever path the file names.
#[cfg(target_os = "linux")]
fn group_limits(proc_cgroup: &str, mount: &Path) -> Vec<GroupLimit> {
    let mut out: Vec<GroupLimit> = Vec::new();
    for line in proc_cgroup.lines() {
        let mut parts = line.splitn(3, ':');
        let (Some(id), Some(controllers), Some(path)) = (parts.next(), parts.next(), parts.next()) else {
            continue;
        };
        let (root, names) = if id == "0" && controllers.is_empty() {
            (mount.to_path_buf(), GROUP_V2)
        } else if controllers.split(',').any(|c| c == "memory") {
            (mount.join("memory"), GROUP_V1)
        } else {
            continue;
        };
        let own = root.join(path.trim_start_matches('/'));
        for dir in own.ancestors().take_while(|d| d.starts_with(&root)) {
            let g = GroupLimit {
                dir: dir.to_path_buf(),
                names,
            };
            if g.memory().is_some() {
                out.push(g);
            }
        }
    }
    out
}

/// RAM that this process may still allocate itself: `host_memory` within the limits of its control groups, which would
/// kill it beyond them. Not for buffers that the GPU reads from RAM, which do not count towards those limits (amdgpu).
pub fn own_memory() -> HostMemory {
    #[allow(unused_mut)]
    let mut m = host_memory();
    #[cfg(target_os = "linux")]
    {
        static LIMITS: std::sync::OnceLock<Vec<GroupLimit>> = std::sync::OnceLock::new();
        let limits = LIMITS.get_or_init(|| {
            let proc = fs::read_to_string("/proc/self/cgroup").unwrap_or_default();
            group_limits(&proc, Path::new("/sys/fs/cgroup"))
        });
        for g in limits.iter().filter_map(GroupLimit::memory) {
            m.total_bytes = m.total_bytes.min(g.total_bytes);
            // 0 means unknown.
            m.available_bytes = m.available_bytes.min(g.available_bytes.max(1));
        }
    }
    m
}

/// True when any battery under `root` (normally `/sys/class/power_supply`) reports `Discharging`.
pub fn on_battery_in(root: &Path) -> bool {
    let Ok(rd) = fs::read_dir(root) else { return false };
    for e in rd.flatten() {
        let p = e.path();
        let is_bat = read_trim(p.join("type")).is_some_and(|t| t.eq_ignore_ascii_case("battery"))
            || e.file_name().to_str().is_some_and(|n| n.starts_with("BAT"));
        if is_bat && read_trim(p.join("status")).is_some_and(|s| s.eq_ignore_ascii_case("discharging")) {
            return true;
        }
    }
    false
}

/// True when the system is currently running on battery power (Linux `/sys/class/power_supply` or Windows `GetSystemPowerStatus`).
pub fn on_battery() -> bool {
    #[cfg(target_os = "linux")]
    {
        on_battery_in(Path::new("/sys/class/power_supply"))
    }
    #[cfg(windows)]
    {
        #[repr(C)]
        struct SystemPowerStatus {
            ac_line_status: u8,
            battery_flag: u8,
            battery_life_percent: u8,
            system_status_flag: u8,
            battery_life_time: u32,
            battery_full_life_time: u32,
        }
        extern "system" {
            fn GetSystemPowerStatus(buf: *mut SystemPowerStatus) -> i32;
        }
        let mut st = SystemPowerStatus {
            ac_line_status: 255,
            battery_flag: 0,
            battery_life_percent: 0,
            system_status_flag: 0,
            battery_life_time: 0,
            battery_full_life_time: 0,
        };
        // SAFETY: `st` is a correctly sized, initialized SYSTEM_POWER_STATUS.
        unsafe { GetSystemPowerStatus(&mut st) != 0 && st.ac_line_status == 0 }
    }
    #[cfg(not(any(target_os = "linux", windows)))]
    {
        false
    }
}

pub fn cpu_info() -> CpuInfo {
    #[cfg(target_arch = "x86_64")]
    let (avx2, fma, f16c) = (
        is_x86_feature_detected!("avx2"),
        is_x86_feature_detected!("fma"),
        is_x86_feature_detected!("f16c"),
    );
    #[cfg(not(target_arch = "x86_64"))]
    let (avx2, fma, f16c) = (false, false, false);
    CpuInfo {
        avx2,
        fma,
        f16c,
        logical_cpus: std::thread::available_parallelism().map(|n| n.get()).unwrap_or(1),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[cfg(target_os = "linux")]
    #[test]
    fn control_group_limits() {
        let root = std::env::temp_dir().join(format!("ocak-cgroup-{}", std::process::id()));
        let _ = fs::remove_dir_all(&root);
        let write = |dir: &str, file: &str, text: &str| {
            fs::create_dir_all(root.join(dir)).unwrap();
            fs::write(root.join(dir).join(file), text).unwrap();
        };
        // v2: the group's parent has the limit.
        write("a.slice/b.scope", "memory.max", "max\n");
        write("a.slice/b.scope", "memory.current", "100\n");
        write("a.slice", "memory.max", "8000\n");
        write("a.slice", "memory.current", "5000\n");
        write(
            "a.slice",
            "memory.stat",
            "anon 2000\nfile 3000\ninactive_file 1000\nactive_file 1500\n",
        );
        let found = group_limits("0::/a.slice/b.scope\n", &root);
        assert_eq!(found.len(), 1);
        let m = found[0].memory().unwrap();
        assert_eq!((m.total_bytes, m.available_bytes), (8000, 5500));
        // v1, in a container that does not see the group its file names: the root of the mount counts.
        write("memory", "memory.limit_in_bytes", "4000\n");
        write("memory", "memory.usage_in_bytes", "3900\n");
        write(
            "memory",
            "memory.stat",
            "inactive_file 7\ntotal_inactive_file 400\ntotal_active_file 0\n",
        );
        let found = group_limits("5:cpu:/x\n4:memory:/docker/abc\n", &root);
        assert_eq!(found.len(), 1);
        assert_eq!(found[0].memory().unwrap().available_bytes, 500);
        // No limit.
        write("memory", "memory.limit_in_bytes", "9223372036854771712\n");
        assert!(group_limits("4:memory:/docker/abc\n", &root).is_empty());
        assert!(group_limits("", &root).is_empty());
        let _ = fs::remove_dir_all(&root);
    }
    #[test]
    fn meminfo_parses() {
        let m = parse_meminfo("MemTotal:       1000 kB\nMemFree: 5 kB\nMemAvailable:    400 kB\n");
        assert_eq!(m.total_bytes, 1000 * 1024);
        assert_eq!(m.available_bytes, 400 * 1024);
        let pool = |kb: u64| parse_meminfo(&format!("MemTotal: 1000 kB\nMemAvailable: 400 kB\nGPUReclaim: {kb} kB\n")).available_bytes;
        assert_eq!((pool(300), pool(5000)), (700 * 1024, 1000 * 1024));
    }

    #[test]
    fn battery_status_detection() {
        let root = std::env::temp_dir().join(format!("ocak-bat-test-{}", std::process::id()));
        let _ = fs::remove_dir_all(&root);
        let bat = root.join("BAT0");
        fs::create_dir_all(&bat).unwrap();
        fs::write(bat.join("type"), "Battery\n").unwrap();
        fs::write(bat.join("status"), "Full\n").unwrap();
        assert!(!on_battery_in(&root));
        fs::write(bat.join("status"), "Discharging\n").unwrap();
        assert!(on_battery_in(&root));
        let _ = fs::remove_dir_all(&root);
    }
    #[test]
    fn discovery_on_fake_tree() {
        let root = std::env::temp_dir().join(format!("ocak-sysfs-test-{}", std::process::id()));
        let dev = root.join("card7/device");
        fs::create_dir_all(dev.join("hwmon/hwmon3")).unwrap();
        fs::write(dev.join("vendor"), "0x1002\n").unwrap();
        fs::write(dev.join("device"), "0x73df\n").unwrap();
        fs::write(dev.join("mem_info_vram_total"), "1000\n").unwrap();
        fs::write(dev.join("mem_info_vram_used"), "100\n").unwrap();
        fs::write(dev.join("hwmon/hwmon3/power1_average"), "29000000\n").unwrap();
        fs::write(dev.join("hwmon/hwmon3/temp1_input"), "45000\n").unwrap();
        let g = discover_amd_gpu_in(&root).unwrap();
        assert_eq!(g.card, "card7");
        assert_eq!(g.device_id, 0x73df);
        let t = g.telemetry();
        assert_eq!(t.vram_total_bytes, 1000);
        assert!((t.power_watts - 29.0).abs() < 1e-9);
        assert!((t.temp_celsius - 45.0).abs() < 1e-9);
        let _ = fs::remove_dir_all(root);
    }

    /// An integrated card that enumerates first (small carve-out) loses to the discrete one.
    #[test]
    fn discovery_prefers_the_card_with_most_vram() {
        let root = std::env::temp_dir().join(format!("ocak-sysfs-test2-{}", std::process::id()));
        for (card, total) in [("card1", "536870912"), ("card10", "12884901888"), ("card2", "1000")] {
            let dev = root.join(card).join("device");
            fs::create_dir_all(&dev).unwrap();
            fs::write(dev.join("vendor"), "0x1002\n").unwrap();
            fs::write(dev.join("mem_info_vram_total"), format!("{total}\n")).unwrap();
        }
        assert_eq!(discover_amd_gpu_in(&root).unwrap().card, "card10");
        let _ = fs::remove_dir_all(root);
    }

    /// Two AMD cards: the address decides, not the size.
    #[test]
    fn lookup_by_pci_address() {
        let root = std::env::temp_dir().join(format!("ocak-sysfs-test3-{}", std::process::id()));
        let _ = fs::remove_dir_all(&root);
        let add = |card: &str, total: &str, pci: Option<&str>| {
            let dev = root.join(card).join("device");
            fs::create_dir_all(&dev).unwrap();
            fs::write(dev.join("vendor"), "0x1002\n").unwrap();
            fs::write(dev.join("mem_info_vram_total"), format!("{total}\n")).unwrap();
            if let Some(p) = pci {
                fs::write(dev.join("uevent"), format!("DRIVER=amdgpu\nPCI_SLOT_NAME={p}\n")).unwrap();
            }
        };
        let at = |pci: Option<&str>| amd_gpu_at_in(&root, pci).map(|g| g.card);
        assert_eq!(at(Some("0000:03:00.0")), None);
        // One card: its address does not matter.
        add("card1", "8000", Some("0000:03:00.0"));
        assert_eq!(at(Some("0000:0d:00.0")).as_deref(), Some("card1"));
        add("card2", "16000", Some("0000:0d:00.0"));
        assert_eq!(at(Some("0000:03:00.0")).as_deref(), Some("card1"));
        assert_eq!(at(Some("0000:0D:00.0")).as_deref(), Some("card2"));
        assert_eq!(at(None).as_deref(), Some("card2"));
        assert_eq!(at(Some("0000:44:00.0")), None);
        // Same size: the first card without an address, the right one with it.
        add("card3", "16000", Some("0000:0e:00.0"));
        assert_eq!(at(None).as_deref(), Some("card2"));
        assert_eq!(at(Some("0000:0e:00.0")).as_deref(), Some("card3"));
        // A card whose address cannot be read could be the one.
        add("card4", "1000", None);
        assert_eq!(at(Some("0000:44:00.0")).as_deref(), Some("card2"));
        let _ = fs::remove_dir_all(root);
    }

    #[test]
    fn apu_and_discrete_effective_memory() {
        const GIB: u64 = 1 << 30;
        const MIB: u64 = 1 << 20;

        // Discrete 12 GiB card (e.g. RX 6700 XT) with 16 GiB GTT must NOT be treated as an APU.
        let discrete = GpuTelemetry {
            vram_total_bytes: 12 * GIB,
            vram_used_bytes: GIB,
            gtt_total_bytes: 16 * GIB,
            gtt_used_bytes: 200 * MIB,
            ..Default::default()
        };
        assert!(!discrete.is_apu());
        assert_eq!(discrete.effective_total_bytes(), 12 * GIB);
        assert_eq!(discrete.effective_used_bytes(), GIB);
        assert_eq!(discrete.effective_free_bytes_with_host(24 * GIB), 11 * GIB);

        // 4 GiB discrete card on a 32 GiB desktop must NOT be treated as an APU.
        let small_discrete = GpuTelemetry {
            vram_total_bytes: 4 * GIB,
            vram_used_bytes: 512 * MIB,
            gtt_total_bytes: 16 * GIB,
            gtt_used_bytes: 0,
            ..Default::default()
        };
        assert!(!small_discrete.is_apu());
        assert_eq!(small_discrete.effective_total_bytes(), 4 * GIB);

        // The override wins over the size heuristic in both directions.
        assert!(discrete.is_apu_with(Some(true)));
        assert!(!discrete.is_apu_with(Some(false)));
        // A 2 GiB discrete card looks like an APU to the heuristic; `discrete` corrects it.
        let tiny_discrete = GpuTelemetry {
            vram_total_bytes: 2 * GIB,
            gtt_total_bytes: 16 * GIB,
            ..Default::default()
        };
        assert!(tiny_discrete.is_apu_with(None));
        assert!(!tiny_discrete.is_apu_with(Some(false)));
        // No GPU memory reported: never an APU.
        assert!(!GpuTelemetry::default().is_apu_with(Some(true)));

        // AMD APU (512 MiB UMA carve-out + 5.5 GiB GTT).
        let apu = GpuTelemetry {
            vram_total_bytes: 512 * MIB,
            vram_used_bytes: 384 * MIB,
            gtt_total_bytes: 5632 * MIB,
            gtt_used_bytes: 256 * MIB,
            ..Default::default()
        };
        assert!(apu.is_apu());
        assert_eq!(apu.effective_total_bytes(), 6144 * MIB);
        assert_eq!(apu.effective_used_bytes(), 640 * MIB);
        // Plenty of host RAM -> full VRAM + GTT free (128 + 5376 = 5504 MiB).
        assert_eq!(apu.effective_free_bytes_with_host(7 * GIB), 5504 * MIB);
        // Tight host RAM -> clamped to available host RAM.
        assert_eq!(apu.effective_free_bytes_with_host(4 * GIB), 4 * GIB);
    }

    #[cfg(windows)]
    #[test]
    fn windows_physical_cores_and_battery() {
        let cores = physical_cores().expect("Windows physical_cores");
        let logical = cpu_info().logical_cpus;
        eprintln!(
            "windows physical_cores={cores}, logical_cpus={logical}, on_battery={}",
            on_battery()
        );
        assert!(cores >= 1 && cores <= logical);
    }
}
