//! The end of the Windows session (log-off, shutdown, restart). Windows tells a program that loaded user32, as every Vulkan
//! driver makes it do, by messages to its windows and not by a console event, so this keeps a window that is never shown.
use std::ffi::c_void;
use std::sync::{Condvar, Mutex};
use std::time::Duration;
use tokio::sync::Notify;

const WM_ENDSESSION: u32 = 0x0016;
/// Longer than Windows waits for a program without a visible window.
const MAX_WAIT: Duration = Duration::from_secs(30);

static ENDING: Notify = Notify::const_new();
static SAVED: Mutex<bool> = Mutex::new(false);
static SAVED_CHANGED: Condvar = Condvar::new();

#[repr(C)]
struct WndClass {
    style: u32,
    proc: unsafe extern "system" fn(*mut c_void, u32, usize, isize) -> isize,
    cls_extra: i32,
    wnd_extra: i32,
    instance: *mut c_void,
    icon: *mut c_void,
    cursor: *mut c_void,
    background: *mut c_void,
    menu_name: *const u16,
    class_name: *const u16,
}

#[repr(C)]
struct Msg {
    hwnd: *mut c_void,
    message: u32,
    wparam: usize,
    lparam: isize,
    time: u32,
    pt: [i32; 2],
}

#[link(name = "user32")]
extern "system" {
    fn RegisterClassW(class: *const WndClass) -> u16;
    #[allow(clippy::too_many_arguments)]
    fn CreateWindowExW(
        ex_style: u32,
        class_name: *const u16,
        title: *const u16,
        style: u32,
        x: i32,
        y: i32,
        width: i32,
        height: i32,
        parent: *mut c_void,
        menu: *mut c_void,
        instance: *mut c_void,
        param: *mut c_void,
    ) -> *mut c_void;
    fn DefWindowProcW(hwnd: *mut c_void, message: u32, wparam: usize, lparam: isize) -> isize;
    fn GetMessageW(msg: *mut Msg, hwnd: *mut c_void, first: u32, last: u32) -> i32;
    fn DispatchMessageW(msg: *const Msg) -> isize;
}

extern "system" {
    fn GetModuleHandleW(name: *const u16) -> *mut c_void;
}

/// Windows may end the process as soon as this returns, so it waits for `saved`.
unsafe extern "system" fn on_message(hwnd: *mut c_void, message: u32, wparam: usize, lparam: isize) -> isize {
    // `wparam` is 0 when the session goes on after all.
    if message != WM_ENDSESSION || wparam == 0 {
        return DefWindowProcW(hwnd, message, wparam, lparam);
    }
    ENDING.notify_one();
    let saved = SAVED.lock().unwrap_or_else(|e| e.into_inner());
    drop(SAVED_CHANGED.wait_timeout_while(saved, MAX_WAIT, |saved| !*saved));
    0
}

/// Creates the window and serves its messages on a thread of its own; `ready` gets the window (null: there is none).
fn watch(ready: impl FnOnce(*mut c_void) + Send + 'static) {
    std::thread::spawn(move || {
        let name: Vec<u16> = "ocakd-session-end\0".encode_utf16().collect();
        let null = std::ptr::null_mut();
        // SAFETY: the structures match WNDCLASSW and MSG, and `name` outlives the calls.
        unsafe {
            let instance = GetModuleHandleW(std::ptr::null());
            let class = WndClass {
                style: 0,
                proc: on_message,
                cls_extra: 0,
                wnd_extra: 0,
                instance,
                icon: null,
                cursor: null,
                background: null,
                menu_name: std::ptr::null(),
                class_name: name.as_ptr(),
            };
            RegisterClassW(&class);
            let hwnd = CreateWindowExW(0, name.as_ptr(), name.as_ptr(), 0, 0, 0, 0, 0, null, null, instance, null);
            ready(hwnd);
            if hwnd.is_null() {
                return;
            }
            let mut msg = std::mem::zeroed::<Msg>();
            while GetMessageW(&mut msg, null, 0, 0) > 0 {
                DispatchMessageW(&msg);
            }
        }
    });
}

/// Resolves when the session ends.
pub async fn ending() {
    watch(|hwnd| {
        if hwnd.is_null() {
            tracing::warn!("no window for the end of the session: the conversation is not saved then");
        }
    });
    ENDING.notified().await;
}

/// Lets Windows end the process.
pub fn saved() {
    *SAVED.lock().unwrap_or_else(|e| e.into_inner()) = true;
    SAVED_CHANGED.notify_all();
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::Instant;

    #[test]
    fn session_end_waits_for_the_save() {
        const WM_QUERYENDSESSION: u32 = 0x0011;
        #[link(name = "user32")]
        extern "system" {
            fn SendMessageW(hwnd: *mut c_void, message: u32, wparam: usize, lparam: isize) -> isize;
        }
        let (tx, rx) = std::sync::mpsc::channel();
        watch(move |hwnd| tx.send(hwnd as usize).unwrap());
        let hwnd = rx.recv().unwrap();
        assert_ne!(hwnd, 0);
        // SAFETY: the window lives as long as the process.
        let send = move |message, wparam| unsafe { SendMessageW(hwnd as *mut c_void, message, wparam, 0) };
        let rt = tokio::runtime::Builder::new_current_thread().enable_time().build().unwrap();
        let ending = |ms| rt.block_on(async { tokio::time::timeout(Duration::from_millis(ms), ENDING.notified()).await.is_ok() });

        assert_eq!(send(WM_QUERYENDSESSION, 0), 1, "never holds the end of the session up");
        send(WM_ENDSESSION, 0);
        assert!(!ending(50), "another program refused it");
        let t0 = Instant::now();
        let windows = std::thread::spawn(move || send(WM_ENDSESSION, 1));
        assert!(ending(5000));
        std::thread::sleep(Duration::from_millis(300));
        assert!(!windows.is_finished());
        saved();
        assert_eq!(windows.join().unwrap(), 0);
        assert!(t0.elapsed() < Duration::from_secs(10));
    }
}
