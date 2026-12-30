//! Allocates the next buffers on a thread of its own while the caller fills the current ones. Windows takes about as long
//! to allocate host memory for the GPU as to read the weights that go into it from an NVMe drive.
use std::collections::VecDeque;
use std::sync::{Arc, Condvar, Mutex, MutexGuard};
use std::thread::JoinHandle;

struct State<T> {
    /// Allocated and not taken yet, with their sizes.
    ready: VecDeque<(u64, T)>,
    /// Bytes in `ready`, the allocation in progress included.
    ahead: u64,
    /// Every size is allocated, an allocation failed, or nobody wants more.
    done: bool,
}

struct Shared<T> {
    state: Mutex<State<T>>,
    changed: Condvar,
}

impl<T> Shared<T> {
    fn lock(&self) -> MutexGuard<'_, State<T>> {
        self.state.lock().unwrap_or_else(|e| e.into_inner())
    }

    /// Ends the allocations and frees what was not taken (outside the lock: freeing a buffer may wait for the GPU).
    fn stop(&self) {
        let unused = {
            let mut s = self.lock();
            s.done = true;
            std::mem::take(&mut s.ready)
        };
        self.changed.notify_all();
        drop(unused);
    }
}

pub(crate) struct AllocAhead<T> {
    shared: Arc<Shared<T>>,
    thread: Option<JoinHandle<()>>,
}

impl<T: Send + 'static> AllocAhead<T> {
    /// Starts allocating `sizes` in this order, at most `limit` bytes ahead of `take` (one buffer when it is larger).
    /// `None` when the thread cannot be started.
    pub(crate) fn start(sizes: Vec<u64>, limit: u64, alloc: impl Fn(u64) -> Option<T> + Send + 'static) -> Option<Self> {
        let shared = Arc::new(Shared {
            state: Mutex::new(State {
                ready: VecDeque::new(),
                ahead: 0,
                done: false,
            }),
            changed: Condvar::new(),
        });
        let sh = Arc::clone(&shared);
        let work = move || {
            for size in sizes {
                {
                    let mut s = sh.lock();
                    while !s.done && s.ahead > 0 && s.ahead + size > limit {
                        s = sh.changed.wait(s).unwrap_or_else(|e| e.into_inner());
                    }
                    if s.done {
                        return;
                    }
                    s.ahead += size;
                }
                let Some(b) = alloc(size) else { return sh.stop() };
                let mut s = sh.lock();
                if s.done {
                    drop(s);
                    return; // frees `b`
                }
                s.ready.push_back((size, b));
                drop(s);
                sh.changed.notify_all();
            }
            sh.lock().done = true;
            sh.changed.notify_all();
        };
        let thread = std::thread::Builder::new().name("alloc-ahead".into()).spawn(work).ok()?;
        Some(Self {
            shared,
            thread: Some(thread),
        })
    }

    /// The next buffer, which must be of `size` bytes; waits for it. `None` when the caller has to allocate it: all were
    /// taken, or an allocation failed (then the buffers allocated ahead are freed and every later call gives `None`).
    pub(crate) fn take(&self, size: u64) -> Option<T> {
        let mut s = self.shared.lock();
        while s.ready.is_empty() && !s.done {
            s = self.shared.changed.wait(s).unwrap_or_else(|e| e.into_inner());
        }
        if s.ready.front().is_some_and(|b| b.0 != size) {
            drop(s);
            self.shared.stop();
            return None;
        }
        let (_, b) = s.ready.pop_front()?;
        s.ahead -= size;
        drop(s);
        self.shared.changed.notify_all();
        Some(b)
    }
}

impl<T> Drop for AllocAhead<T> {
    fn drop(&mut self) {
        self.shared.stop();
        if let Some(t) = self.thread.take() {
            let _ = t.join();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicU64, Ordering::SeqCst};
    use std::time::{Duration, Instant};

    /// Counts the bytes allocated and not freed, and the most there ever were.
    #[derive(Default)]
    struct Count {
        live: AtomicU64,
        most: AtomicU64,
    }
    struct Buf(u64, Arc<Count>);
    impl Drop for Buf {
        fn drop(&mut self) {
            self.1.live.fetch_sub(self.0, SeqCst);
        }
    }
    fn alloc(c: &Arc<Count>, size: u64) -> Buf {
        let live = c.live.fetch_add(size, SeqCst) + size;
        c.most.fetch_max(live, SeqCst);
        Buf(size, Arc::clone(c))
    }
    fn wait_for(what: impl Fn() -> bool) {
        let t = Instant::now();
        while !what() {
            assert!(t.elapsed() < Duration::from_secs(10), "timed out");
            std::thread::yield_now();
        }
    }

    #[test]
    fn alloc_ahead_keeps_the_order_and_the_limit() {
        let c = Arc::new(Count::default());
        let sizes: Vec<u64> = (0..50).map(|i| 60 + i % 3 * 20).chain([500, 70]).collect();
        let c2 = Arc::clone(&c);
        let a = AllocAhead::start(sizes.clone(), 256, move |n| Some(alloc(&c2, n))).unwrap();
        for &n in &sizes {
            let b = a.take(n).expect("allocated ahead");
            assert_eq!(b.0, n);
        }
        // One taken and at most 256 ahead, or a single one that is larger.
        assert!(c.most.load(SeqCst) <= 500 + 256, "{}", c.most.load(SeqCst));
        assert!(a.take(70).is_none());
        drop(a);
        assert_eq!(c.live.load(SeqCst), 0);
    }

    #[test]
    fn alloc_ahead_does_not_run_past_the_limit() {
        let c = Arc::new(Count::default());
        let c2 = Arc::clone(&c);
        let a = AllocAhead::start(vec![100; 10], 256, move |n| Some(alloc(&c2, n))).unwrap();
        wait_for(|| c.live.load(SeqCst) == 200);
        std::thread::sleep(Duration::from_millis(50));
        assert_eq!(c.live.load(SeqCst), 200);
        // Dropped early, as when the load fails: the thread ends and nothing stays allocated.
        drop(a);
        assert_eq!(c.live.load(SeqCst), 0);
        assert_eq!(c.most.load(SeqCst), 200);
    }

    #[test]
    fn alloc_ahead_frees_everything_after_a_failure() {
        let c = Arc::new(Count::default());
        let (c2, calls) = (Arc::clone(&c), Arc::new(AtomicU64::new(0)));
        let calls2 = Arc::clone(&calls);
        let fail_third = move |n| (calls2.fetch_add(1, SeqCst) != 2).then(|| alloc(&c2, n));
        let a = AllocAhead::start(vec![100; 10], 1000, fail_third).unwrap();
        wait_for(|| calls.load(SeqCst) == 3 && c.live.load(SeqCst) == 0);
        assert!(a.take(100).is_none() && a.take(100).is_none());
        assert_eq!(calls.load(SeqCst), 3);
    }

    #[test]
    fn alloc_ahead_gives_up_on_another_size() {
        let c = Arc::new(Count::default());
        let c2 = Arc::clone(&c);
        let a = AllocAhead::start(vec![100; 4], 256, move |n| Some(alloc(&c2, n))).unwrap();
        assert!(a.take(90).is_none());
        assert!(a.take(100).is_none());
        drop(a);
        assert_eq!(c.live.load(SeqCst), 0);
    }
}
