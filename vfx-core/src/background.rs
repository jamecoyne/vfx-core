//! Threads that work in the background and end by themselves: a device opening or being dropped,
//! face models loading. A host target stops them when the host unloads the plugin.

use std::io;
use std::mem::DropGuard;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Mutex, MutexGuard};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

/// How long an unload or a quit waits in [`stop`]. A thread that is still in the driver then is
/// left to finish.
pub const STOP_LIMIT: Duration = Duration::from_secs(2);

static THREADS: Mutex<Vec<JoinHandle<()>>> = Mutex::new(Vec::new());
static HOOKS: Mutex<Vec<fn()>> = Mutex::new(Vec::new());
/// Counts up when a stop begins and again when it ends, so it is odd during one.
static STOPS: AtomicU64 = AtomicU64::new(0);
static STOPPING: Mutex<()> = Mutex::new(());

fn lock<T>(mutex: &Mutex<T>) -> MutexGuard<'_, T> {
    mutex.lock().unwrap_or_else(|e| e.into_inner())
}

/// Runs `work` on a thread that [`stop`] waits for.
pub fn spawn(name: &str, work: impl FnOnce() + Send + 'static) -> io::Result<()> {
    let thread = std::thread::Builder::new().name(name.into()).spawn(work)?;
    let mut threads = lock(&THREADS);
    threads.retain(|thread| !thread.is_finished());
    threads.push(thread);
    Ok(())
}

/// Tells long work whether a [`stop`] is under way or has begun since the token was made.
#[derive(Clone, Copy, Debug)]
pub struct StopToken(u64);

impl StopToken {
    pub fn new() -> Self {
        Self(STOPS.load(Ordering::SeqCst))
    }

    pub fn stopped(self) -> bool {
        let stops = STOPS.load(Ordering::SeqCst);
        stops != self.0 || stops % 2 == 1
    }
}

impl Default for StopToken {
    fn default() -> Self {
        Self::new()
    }
}

/// Has every [`stop`] call `hook`, once per stop however often it is added. The hook wakes or
/// cancels work and doesn't block.
pub fn on_stop(hook: fn()) {
    let mut hooks = lock(&HOOKS);
    if !hooks.iter().any(|&known| std::ptr::fn_addr_eq(known, hook)) {
        hooks.push(hook);
    }
}

/// Stops the work under way and waits at most `limit` for its threads to end. Returns whether they
/// did. Work started afterwards runs as before.
pub fn stop(limit: Duration) -> bool {
    let _stopping = lock(&STOPPING);
    let deadline = Instant::now() + limit;
    STOPS.fetch_add(1, Ordering::SeqCst);
    let _ended = DropGuard::new((), |()| {
        STOPS.fetch_add(1, Ordering::SeqCst);
    });
    let hooks = lock(&HOOKS).clone();
    for hook in hooks {
        hook();
    }
    loop {
        let Some(thread) = lock(&THREADS).pop() else {
            return true;
        };
        if !ended_by(&thread, deadline) {
            lock(&THREADS).push(thread);
            return false;
        }
    }
}

/// Ends the process with `code`, whatever runs in the background. Returning from `main` instead
/// destroys ONNX Runtime's statics under a thread that loads a model.
pub fn exit(code: i32) -> ! {
    // Windows ends the other threads before anything is destroyed.
    if !cfg!(windows) {
        stop(STOP_LIMIT);
    }
    std::process::exit(code)
}

/// Waits for `thread` until `deadline`. A thread the system ended, as it does while the process
/// exits, never counts as finished in std, so this asks the system.
#[cfg(windows)]
fn ended_by(thread: &JoinHandle<()>, deadline: Instant) -> bool {
    use std::os::windows::io::AsRawHandle;
    use windows_sys::Win32::Foundation::WAIT_OBJECT_0;
    use windows_sys::Win32::System::Threading::WaitForSingleObject;
    let left = deadline.saturating_duration_since(Instant::now());
    // SAFETY: `thread` owns the handle and outlives the call.
    unsafe { WaitForSingleObject(thread.as_raw_handle(), left.as_millis() as u32) == WAIT_OBJECT_0 }
}

#[cfg(not(windows))]
fn ended_by(thread: &JoinHandle<()>, deadline: Instant) -> bool {
    while !thread.is_finished() {
        if Instant::now() >= deadline {
            return false;
        }
        std::thread::sleep(Duration::from_millis(1));
    }
    true
}

#[cfg(test)]
mod tests {
    use std::sync::mpsc::channel;

    use super::*;

    /// The tests share the process's threads, so they take turns.
    static TURN: Mutex<()> = Mutex::new(());

    #[test]
    fn stop_ends_token_loop() {
        let _turn = lock(&TURN);
        let token = StopToken::new();
        spawn("test work", move || {
            while !token.stopped() {
                std::thread::sleep(Duration::from_millis(1));
            }
        })
        .unwrap();
        assert!(stop(Duration::from_secs(10)));
        assert!(!StopToken::new().stopped(), "later work starts stopped");
    }

    #[test]
    fn stop_returns_at_limit() {
        let _turn = lock(&TURN);
        let (release, held) = channel::<()>();
        spawn("test work", move || _ = held.recv()).unwrap();
        let started = Instant::now();
        assert!(!stop(Duration::from_millis(50)));
        assert!(started.elapsed() < Duration::from_secs(5));
        drop(release);
        assert!(stop(Duration::from_secs(10)));
    }
}
