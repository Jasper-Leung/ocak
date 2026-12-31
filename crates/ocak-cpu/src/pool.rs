//! `parallel_for` for the short parallel steps of the CPU kernels: Rayon, or with `OCAK_CPU_SPIN=1` a pool whose workers
//! spin between steps instead of sleeping.
//!
//! A token takes 4-5 parallel steps per layer (100-250 us each) with 10-50 us of serial work between them, and Rayon spends
//! some time on waking and stealing. Spinning saves that on an idle machine: 4-10% faster decode on a Ryzen 5 5500U laptop,
//! nothing measurable on a desktop 5600. It is off by default because spinning threads use up their time slices: with 4
//! other busy threads on the 5600, decode fell to half of Rayon's (27 -> 13 tok/s).
//!
//! Workers park after ~0.5 ms without work. Nested and concurrent callers use Rayon, so there is no deadlock.

use rayon::prelude::*;
use std::cell::UnsafeCell;
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Condvar, Mutex, OnceLock};

#[repr(align(64))]
struct PaddedAtomicU64(AtomicU64);

#[repr(align(64))]
struct PaddedAtomicUsize(AtomicUsize);

#[repr(align(64))]
struct PaddedAtomicBool(AtomicBool);

#[derive(Copy, Clone)]
struct JobDesc {
    func: fn(*const (), usize),
    data: *const (),
    n_jobs: usize,
}

// SAFETY: Only written while `busy` is held and no worker has joined; read by workers only after joining (`state`).
unsafe impl Sync for JobDesc {}

struct SpinPool {
    n_threads: usize,
    active_workers: AtomicUsize,
    busy: PaddedAtomicBool,
    /// The number of the current job (from bit 16), whether workers may still join it (`OPEN`), and how many have.
    state: PaddedAtomicU64,
    next_job: PaddedAtomicUsize,
    done: PaddedAtomicUsize,
    sleeping: PaddedAtomicUsize,
    /// What a worker's part of the current job panicked with; the caller passes it on, as Rayon does.
    panic: Mutex<Option<Box<dyn std::any::Any + Send>>>,
    job: UnsafeCell<JobDesc>,
    park_lock: Mutex<()>,
    park_cv: Condvar,
}

// SAFETY: Synchronized via `busy` + `state` (Acquire/Release) + `done` (Acquire/Release).
unsafe impl Sync for SpinPool {}

fn noop(_: *const (), _: usize) {}

const OPEN: u64 = 1 << 15;
const JOINED: u64 = OPEN - 1;
/// Spins of a caller that waits for the last parts before it lets other threads run on its core.
const WAIT_SPINS: u32 = 2_000;

/// Spin cycles before parking on the condvar (~0.5–1 ms on modern x86_64/ARM).
const SPIN_ITERS: u32 = 65_536;

impl SpinPool {
    fn new(n_threads: usize) -> &'static Self {
        let pool = Box::leak(Box::new(Self {
            n_threads,
            active_workers: AtomicUsize::new(0),
            busy: PaddedAtomicBool(AtomicBool::new(false)),
            state: PaddedAtomicU64(AtomicU64::new(0)),
            next_job: PaddedAtomicUsize(AtomicUsize::new(0)),
            done: PaddedAtomicUsize(AtomicUsize::new(0)),
            sleeping: PaddedAtomicUsize(AtomicUsize::new(0)),
            panic: Mutex::new(None),
            job: UnsafeCell::new(JobDesc {
                func: noop,
                data: std::ptr::null(),
                n_jobs: 0,
            }),
            park_lock: Mutex::new(()),
            park_cv: Condvar::new(),
        }));
        let mut spawned = 0usize;
        for wid in 1..n_threads {
            let p: &'static Self = pool;
            if std::thread::Builder::new()
                .name(format!("ocak-cpu-{wid}"))
                .spawn(move || p.worker_loop())
                .is_ok()
            {
                spawned += 1;
            }
        }
        pool.active_workers.store(spawned, Ordering::Release);
        pool
    }

    fn worker_loop(&self) {
        let mut last = 0u64;
        loop {
            let mut cur = self.state.0.load(Ordering::Acquire);
            let mut spins = 0u32;
            while cur >> 16 == last && spins < SPIN_ITERS {
                std::hint::spin_loop();
                cur = self.state.0.load(Ordering::Acquire);
                spins += 1;
            }
            if cur >> 16 == last {
                self.sleeping.0.fetch_add(1, Ordering::SeqCst);
                let mut guard = self.park_lock.lock().unwrap_or_else(|e| e.into_inner());
                loop {
                    cur = self.state.0.load(Ordering::SeqCst);
                    if cur >> 16 != last {
                        break;
                    }
                    guard = self.park_cv.wait(guard).unwrap_or_else(|e| e.into_inner());
                }
                drop(guard);
                self.sleeping.0.fetch_sub(1, Ordering::SeqCst);
            }
            // Join the job, unless its caller has finished it alone: a worker that the system runs late holds nobody up.
            while cur & OPEN != 0 {
                match self
                    .state
                    .0
                    .compare_exchange_weak(cur, cur + 1, Ordering::AcqRel, Ordering::Acquire)
                {
                    Ok(_) => break,
                    Err(now) => cur = now,
                }
            }
            last = cur >> 16;
            if cur & OPEN == 0 {
                continue;
            }
            // SAFETY: the caller keeps the job in place until everyone who joined is done.
            let desc = unsafe { *self.job.get() };
            let res = catch_unwind(AssertUnwindSafe(|| loop {
                let j = self.next_job.0.fetch_add(1, Ordering::Relaxed);
                if j >= desc.n_jobs {
                    break;
                }
                (desc.func)(desc.data, j);
            }));
            if let Err(payload) = res {
                self.panic.lock().unwrap_or_else(|e| e.into_inner()).get_or_insert(payload);
            }
            self.done.0.fetch_add(1, Ordering::Release);
        }
    }
}

fn spin_enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var("OCAK_CPU_SPIN").is_ok_and(|v| v == "1"))
}

fn global_pool() -> &'static SpinPool {
    static POOL: OnceLock<&'static SpinPool> = OnceLock::new();
    POOL.get_or_init(|| {
        let n = rayon::current_num_threads().max(1);
        SpinPool::new(n)
    })
}

/// True when the global spin pool is currently executing a parallel dispatch (used to avoid nested parallelism).
#[inline]
pub fn is_busy() -> bool {
    spin_enabled() && global_pool().busy.0.load(Ordering::Relaxed)
}

thread_local! {
    /// This thread runs the outermost work of `install`.
    static INSTALLED: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// `pool.install(f)` for `f` with kernels one after another: they may use the pool's threads, as `in_parallel` says.
pub fn install<R: Send>(pool: &rayon::ThreadPool, f: impl FnOnce() -> R + Send) -> R {
    struct Restore(bool);
    impl Drop for Restore {
        fn drop(&mut self) {
            INSTALLED.set(self.0);
        }
    }
    pool.install(|| {
        let _restore = Restore(INSTALLED.replace(true));
        f()
    })
}

/// Whether the caller is a part of parallel work, where a kernel should not split its own.
#[inline]
pub fn in_parallel() -> bool {
    (rayon::current_thread_index().is_some() && !INSTALLED.get()) || is_busy()
}

/// Number of worker threads in the CPU pool (matches Rayon's thread count).
#[inline]
pub fn num_threads() -> usize {
    if spin_enabled() {
        global_pool().n_threads
    } else {
        rayon::current_num_threads().max(1)
    }
}

struct BusyGuard<'a>(&'a SpinPool);
impl Drop for BusyGuard<'_> {
    fn drop(&mut self) {
        self.0.busy.0.store(false, Ordering::Release);
    }
}

/// Execute `f(0..n_jobs)` in parallel across the persistent spin pool when called from an outer
/// thread, falling back to Rayon for nested/concurrent callers or without `OCAK_CPU_SPIN=1`.
#[inline]
pub fn parallel_for<F: Fn(usize) + Sync + Send>(n_jobs: usize, f: F) {
    if n_jobs == 0 {
        return;
    }
    if n_jobs == 1 {
        f(0);
        return;
    }
    if !spin_enabled() || rayon::current_thread_index().is_some() {
        (0..n_jobs).into_par_iter().for_each(f);
        return;
    }
    let pool = global_pool();
    if pool.n_threads <= 1 {
        for j in 0..n_jobs {
            f(j);
        }
        return;
    }
    if pool
        .busy
        .0
        .compare_exchange(false, true, Ordering::Acquire, Ordering::Relaxed)
        .is_err()
    {
        (0..n_jobs).into_par_iter().for_each(f);
        return;
    }
    let _guard = BusyGuard(pool);

    fn trampoline<F: Fn(usize) + Sync>(data: *const (), idx: usize) {
        // SAFETY: `data` points to `f` on the caller's stack, valid until everyone who joined is done.
        let f = unsafe { &*(data as *const F) };
        f(idx);
    }

    let n_workers = pool.active_workers.load(Ordering::Acquire);
    if n_workers == 0 {
        for j in 0..n_jobs {
            f(j);
        }
        return;
    }
    // SAFETY: Exclusively owned while `busy == true`: the last job is closed and all who joined it are done.
    unsafe {
        *pool.job.get() = JobDesc {
            func: trampoline::<F>,
            data: (&f as *const F) as *const (),
            n_jobs,
        };
    }
    pool.next_job.0.store(0, Ordering::Relaxed);
    pool.done.0.store(0, Ordering::Relaxed);
    let number = (pool.state.0.load(Ordering::Relaxed) >> 16) + 1;
    pool.state.0.store(number << 16 | OPEN, Ordering::SeqCst);
    if pool.sleeping.0.load(Ordering::SeqCst) > 0 {
        let _lk = pool.park_lock.lock().unwrap_or_else(|e| e.into_inner());
        pool.park_cv.notify_all();
    }

    // Main thread participates as worker 0; catch unwind so we always wait for workers before returning.
    let main_res = catch_unwind(AssertUnwindSafe(|| loop {
        let j = pool.next_job.0.fetch_add(1, Ordering::Relaxed);
        if j >= n_jobs {
            break;
        }
        f(j);
    }));

    let joined = (pool.state.0.fetch_and(!OPEN, Ordering::AcqRel) & JOINED) as usize;
    let mut spins = 0u32;
    while pool.done.0.load(Ordering::Acquire) < joined {
        if spins < WAIT_SPINS {
            spins += 1;
            std::hint::spin_loop();
        } else {
            std::thread::yield_now();
        }
    }
    let worker = pool.panic.lock().unwrap_or_else(|e| e.into_inner()).take();
    if let Some(payload) = main_res.err().or(worker) {
        std::panic::resume_unwind(payload);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn spin_pool_parallel_for_stress_nested_and_park_wake() {
        // Repeated bursts, idle sleep (exercises park/wake), and nested/concurrent fallback.
        for round in 0..200usize {
            let n = (round % 97) + 1;
            let sum = AtomicUsize::new(0);
            parallel_for(n, |i| {
                sum.fetch_add(i + 1, Ordering::Relaxed);
            });
            assert_eq!(sum.load(Ordering::Relaxed), n * (n + 1) / 2);
            if round == 50 {
                std::thread::sleep(std::time::Duration::from_millis(5));
            }
        }
        // Nested parallel_for must not deadlock.
        let total = AtomicUsize::new(0);
        parallel_for(16, |i| {
            parallel_for(8, |j| {
                total.fetch_add(i * 8 + j + 1, Ordering::Relaxed);
            });
        });
        assert_eq!(total.load(Ordering::Relaxed), 128 * 129 / 2);
    }

    #[test]
    fn work_in_an_own_pool_may_be_split() {
        assert!(!in_parallel());
        let pool = rayon::ThreadPoolBuilder::new().num_threads(2).build().unwrap();
        assert!(pool.install(in_parallel));
        assert!(!install(&pool, in_parallel));
        assert!(pool.install(in_parallel));
        assert!(!in_parallel());
    }

    #[test]
    fn a_panic_in_any_part_reaches_the_caller() {
        for bad in 0..64 {
            let r = catch_unwind(|| {
                parallel_for(64, |i| {
                    std::thread::sleep(std::time::Duration::from_micros(20));
                    assert!(i != bad, "part {i}");
                })
            });
            assert!(r.is_err(), "part {bad}");
        }
        parallel_for(64, |_| ());
    }
}
