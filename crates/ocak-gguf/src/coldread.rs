//! Reads weights that are not in memory yet with a few large parallel reads.
//!
//! Weights are copied to the GPU straight from the file mapping. When the file is not in the page cache, every such copy
//! faults the pages in through small read-ahead windows (about 0.8 GiB/s on an NVMe drive that delivers 2.4 GiB/s).
//! `copy` finds the file behind a source address and reads the missing parts itself. A file that would fill most of the
//! free RAM is read past the page cache (`O_DIRECT`), so loading does not push out the memory of other programs or the
//! weights that stay mapped. Linux only; elsewhere, or with `OCAK_COLD_READ=0`, `copy` does nothing.

/// Bytes per read.
#[cfg(target_os = "linux")]
const CHUNK: usize = 2 << 20;

#[cfg(target_os = "linux")]
mod imp {
    use super::CHUNK;
    use std::fs::{File, OpenOptions};
    use std::os::fd::AsRawFd;
    use std::os::unix::fs::{FileExt, OpenOptionsExt};
    use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
    use std::sync::{Arc, OnceLock, RwLock};

    const PAGE: usize = 4096;
    const THREADS: usize = 4;

    struct Map {
        start: usize,
        len: usize,
        file: File,
        /// The same file opened past the page cache; `None` when it fits in RAM or the file system cannot do it.
        direct: OnceLock<Option<File>>,
    }

    static MAPS: RwLock<Vec<Arc<Map>>> = RwLock::new(Vec::new());

    fn enabled() -> bool {
        static V: OnceLock<bool> = OnceLock::new();
        *V.get_or_init(|| std::env::var("OCAK_COLD_READ").as_deref() != Ok("0"))
    }

    fn available_ram() -> Option<u64> {
        let t = std::fs::read_to_string("/proc/meminfo").ok()?;
        let kb = t.lines().find_map(|l| l.strip_prefix("MemAvailable:"))?;
        Some(kb.trim().trim_end_matches("kB").trim().parse::<u64>().ok()? * 1024)
    }

    impl Map {
        /// Whether the file is too large to be worth keeping in the page cache: more than 60 % of the free RAM.
        fn direct(&self) -> Option<&File> {
            self.direct
                .get_or_init(|| {
                    if available_ram().is_none_or(|a| self.len as u64 <= a / 10 * 6) {
                        return None;
                    }
                    // Through /proc, so it is the same file even when the path was replaced meanwhile.
                    OpenOptions::new()
                        .read(true)
                        .custom_flags(libc::O_DIRECT)
                        .open(format!("/proc/self/fd/{}", self.file.as_raw_fd()))
                        .ok()
                })
                .as_ref()
        }

        /// True when nearly all pages of the range are in the page cache.
        fn resident(&self, off: usize, n: usize) -> bool {
            let first = off / PAGE * PAGE;
            let pages = (off + n - first).div_ceil(PAGE);
            let mut v = vec![0u8; pages];
            // SAFETY: a page-aligned range inside the live mapping, one result byte per page.
            let r = unsafe { libc::mincore((self.start + first) as *mut libc::c_void, off + n - first, v.as_mut_ptr().cast()) };
            r != 0 || v.iter().filter(|&&b| b & 1 != 0).count() * 8 >= pages * 7
        }
    }

    /// Keeps a mapping known to `copy`; forgets it on drop.
    pub struct Registration(Arc<Map>);

    impl Registration {
        pub fn new(map: &[u8], file: File) -> Option<Self> {
            // The page size `resident` and `O_DIRECT` count with.
            // SAFETY: sysconf has no preconditions.
            if !enabled() || unsafe { libc::sysconf(libc::_SC_PAGESIZE) } != PAGE as libc::c_long {
                return None;
            }
            let m = Arc::new(Map {
                start: map.as_ptr() as usize,
                len: map.len(),
                file,
                direct: OnceLock::new(),
            });
            MAPS.write().unwrap_or_else(|e| e.into_inner()).push(Arc::clone(&m));
            Some(Self(m))
        }

        /// See `Map::direct`.
        pub fn past_page_cache(&self) -> bool {
            self.0.direct().is_some()
        }
    }

    impl Drop for Registration {
        fn drop(&mut self) {
            MAPS.write().unwrap_or_else(|e| e.into_inner()).retain(|m| !Arc::ptr_eq(m, &self.0));
        }
    }

    /// Page-aligned scratch memory for `O_DIRECT`.
    struct Bounce(*mut u8, std::alloc::Layout);
    impl Bounce {
        fn new() -> Option<Self> {
            let l = std::alloc::Layout::from_size_align(CHUNK + 2 * PAGE, PAGE).ok()?;
            // SAFETY: the size is not zero.
            let p = unsafe { std::alloc::alloc_zeroed(l) };
            (!p.is_null()).then_some(Self(p, l))
        }
    }
    impl Drop for Bounce {
        fn drop(&mut self) {
            // SAFETY: allocated in `new` with this layout.
            unsafe { std::alloc::dealloc(self.0, self.1) }
        }
    }

    /// One part of the file into `dst`; false when it could not be read.
    ///
    /// # Safety
    /// `dst` must be valid for `n` bytes.
    unsafe fn read_part(m: &Map, off: usize, dst: *mut u8, n: usize, bounce: &mut Option<Bounce>) -> bool {
        let Some(d) = m.direct() else {
            return m.file.read_exact_at(std::slice::from_raw_parts_mut(dst, n), off as u64).is_ok();
        };
        if bounce.is_none() {
            *bounce = Bounce::new();
        }
        let Some(b) = bounce.as_ref() else { return false };
        let first = off / PAGE * PAGE;
        let want = off + n - first;
        let buf = std::slice::from_raw_parts_mut(b.0, want.next_multiple_of(PAGE));
        let mut got = 0;
        while got < want {
            match d.read_at(&mut buf[got..], (first + got) as u64) {
                Ok(0) | Err(_) => return false,
                Ok(r) => got += r,
            }
            // A short read that is not at the end of the file and not aligned cannot be continued.
            if got < want && got % PAGE != 0 {
                return false;
            }
        }
        std::ptr::copy_nonoverlapping(b.0.add(off - first), dst, n);
        true
    }

    /// See `super::copy`.
    pub unsafe fn copy(src: *const u8, dst: *mut u8, n: usize) -> bool {
        if n < CHUNK / 2 {
            return false;
        }
        let s = src as usize;
        let map = {
            let maps = MAPS.read().unwrap_or_else(|e| e.into_inner());
            maps.iter().find(|m| s >= m.start && s + n <= m.start + m.len).cloned()
        };
        let Some(m) = map else { return false };
        let base = s - m.start;
        // Reads end on multiples of the chunk size in the file, which keeps them aligned.
        let first_end = (base / CHUNK + 1) * CHUNK;
        let mut parts = vec![(base, first_end.min(base + n))];
        while let Some(&(_, e)) = parts.last().filter(|p| p.1 < base + n) {
            parts.push((e, (e + CHUNK).min(base + n)));
        }
        if parts.iter().all(|&(a, b)| m.resident(a, b - a)) {
            return false; // in memory: the caller's plain copy is faster
        }
        let (next, ok) = (AtomicUsize::new(0), AtomicBool::new(true));
        let dst = dst as usize;
        let work = || {
            let mut bounce = None;
            while let Some(&(a, b)) = parts.get(next.fetch_add(1, Ordering::Relaxed)) {
                let to = (dst + a - base) as *mut u8;
                // SAFETY: disjoint parts of the caller's buffers.
                unsafe {
                    if m.resident(a, b - a) {
                        std::ptr::copy_nonoverlapping((m.start + a) as *const u8, to, b - a);
                    } else if !read_part(&m, a, to, b - a, &mut bounce) {
                        ok.store(false, Ordering::Relaxed);
                        return;
                    }
                }
            }
        };
        std::thread::scope(|sc| {
            for _ in 1..THREADS.min(parts.len()) {
                sc.spawn(work);
            }
            work();
        });
        ok.into_inner()
    }
}

#[cfg(not(target_os = "linux"))]
mod imp {
    pub struct Registration(());
    impl Registration {
        pub fn new(_: &[u8], _: std::fs::File) -> Option<Self> {
            None
        }
        pub fn past_page_cache(&self) -> bool {
            let () = self.0;
            false
        }
    }
    pub unsafe fn copy(_: *const u8, _: *mut u8, _: usize) -> bool {
        false
    }
}

pub(crate) use imp::Registration;

/// Copies `n` bytes from a mapped model file to `dst`, reading the parts that are not in memory directly from the file.
/// False when it did not do the whole copy (not a model file, already in memory, a read error): the caller then copies
/// from the mapping as usual.
///
/// # Safety
/// As for `std::ptr::copy_nonoverlapping`.
pub unsafe fn copy(src: *const u8, dst: *mut u8, n: usize) -> bool {
    imp::copy(src, dst, n)
}

#[cfg(all(test, target_os = "linux"))]
mod tests {
    use super::*;
    use std::os::fd::AsRawFd;

    #[test]
    fn cold_reads_give_the_mapped_bytes() {
        let path = std::env::temp_dir().join(format!("ocak-coldread-{}", std::process::id()));
        let data: Vec<u8> = (0..(9 << 20) + 1234u32).map(|i| (i.wrapping_mul(2654435761) >> 13) as u8).collect();
        std::fs::write(&path, &data).unwrap();
        let file = std::fs::File::open(&path).unwrap();
        let map = unsafe { memmap2::Mmap::map(&file).unwrap() };
        let fd = file.as_raw_fd();
        let reg = Registration::new(&map, file);
        for (off, n) in [
            (0, data.len()),
            (77, 5 << 20),
            (4096, 4 << 20),
            ((3 << 20) + 5, data.len() - (3 << 20) - 5),
        ] {
            unsafe {
                libc::fsync(fd);
                libc::posix_fadvise(fd, 0, 0, libc::POSIX_FADV_DONTNEED);
            }
            let mut out = vec![0u8; n];
            // SAFETY: both ranges are valid for `n` bytes.
            if unsafe { copy(map.as_ptr().add(off), out.as_mut_ptr(), n) } {
                assert!(out == data[off..off + n], "{off} {n}");
            }
        }
        // Not a registered file, and a small piece: left to the caller.
        let mut out = vec![0u8; 4 << 20];
        assert!(!unsafe { copy(data.as_ptr(), out.as_mut_ptr(), out.len()) });
        assert!(!unsafe { copy(map.as_ptr(), out.as_mut_ptr(), 1000) });
        drop(reg);
        assert!(!unsafe { copy(map.as_ptr(), out.as_mut_ptr(), out.len()) });
        std::fs::remove_file(&path).unwrap();
    }
}
