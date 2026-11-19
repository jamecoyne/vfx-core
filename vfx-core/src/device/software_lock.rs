//! One lock for drawing on a software adapter, shared by every plugin file in a process.
//! WARP crashes when two of its devices draw at once from different threads, and each
//! plugin file opens its own device.

use std::marker::PhantomData;
use std::time::Duration;

/// Holds the process's software draw lock. It's released on drop, on the thread that
/// took it.
#[must_use = "the lock is released when the guard is dropped"]
pub struct SoftwareDrawGuard {
    #[cfg(windows)]
    mutex: windows_sys::Win32::Foundation::HANDLE,
    /// A Windows mutex belongs to the thread that took it.
    _thread_bound: PhantomData<*const ()>,
}

/// Another draw held the software draw lock for the whole wait.
#[derive(Debug, thiserror::Error)]
#[error("another draw held the software draw lock for over {0:?}")]
pub struct LockTimeout(pub Duration);

/// Waits up to `timeout` for the software draw lock if `device` is a software adapter;
/// `Ok(None)` for hardware or a refused lock. Hold the guard until the device has done
/// the work it covers. Windows shares the lock across the process's plugin files.
pub fn software_draw_lock(
    device: &wgpu::Device,
    timeout: Duration,
) -> Result<Option<SoftwareDrawGuard>, LockTimeout> {
    if device.adapter_info().device_type != wgpu::DeviceType::Cpu {
        return Ok(None);
    }
    lock(timeout)
}

#[cfg(windows)]
fn lock(timeout: Duration) -> Result<Option<SoftwareDrawGuard>, LockTimeout> {
    use std::sync::OnceLock;
    use windows_sys::Win32::Foundation::{WAIT_ABANDONED, WAIT_OBJECT_0, WAIT_TIMEOUT};
    use windows_sys::Win32::System::Threading::{CreateMutexW, INFINITE, WaitForSingleObject};

    // The handle as an address, which is `Send`. It's never closed: the process holds it.
    static MUTEX: OnceLock<usize> = OnceLock::new();
    let mutex = *MUTEX.get_or_init(|| {
        let name = format!("Local\\vfx-core-software-draw-{}", std::process::id());
        let wide: Vec<u16> = name.encode_utf16().chain([0]).collect();
        // SAFETY: `wide` is a NUL terminated name that outlives the call, and null attributes
        // ask for the default security.
        unsafe { CreateMutexW(std::ptr::null(), 0, wide.as_ptr()) as usize }
    });
    if mutex == 0 {
        return Ok(None);
    }
    let mutex = mutex as windows_sys::Win32::Foundation::HANDLE;
    let millis = u32::try_from(timeout.as_millis()).map_or(INFINITE - 1, |ms| ms.min(INFINITE - 1));
    // SAFETY: `mutex` is a mutex handle this process keeps open.
    let waited = unsafe { WaitForSingleObject(mutex, millis) };
    match waited {
        // An abandoned mutex is still taken: its last holder's thread ended while holding it.
        WAIT_OBJECT_0 | WAIT_ABANDONED => Ok(Some(SoftwareDrawGuard {
            mutex,
            _thread_bound: PhantomData,
        })),
        WAIT_TIMEOUT => Err(LockTimeout(timeout)),
        _ => Ok(None),
    }
}

/// Whether a guard is out, and the signal that it was dropped.
#[cfg(not(windows))]
static HELD: (std::sync::Mutex<bool>, std::sync::Condvar) =
    (std::sync::Mutex::new(false), std::sync::Condvar::new());

#[cfg(not(windows))]
fn lock(timeout: Duration) -> Result<Option<SoftwareDrawGuard>, LockTimeout> {
    let (held, dropped) = &HELD;
    let held = held.lock().unwrap_or_else(|e| e.into_inner());
    let (mut held, waited) = dropped
        .wait_timeout_while(held, timeout, |held| *held)
        .unwrap_or_else(|e| e.into_inner());
    if waited.timed_out() {
        return Err(LockTimeout(timeout));
    }
    *held = true;
    Ok(Some(SoftwareDrawGuard {
        _thread_bound: PhantomData,
    }))
}

impl Drop for SoftwareDrawGuard {
    #[cfg(windows)]
    fn drop(&mut self) {
        // SAFETY: this thread owns the mutex, since the guard can't leave the thread that
        // took it.
        unsafe { windows_sys::Win32::System::Threading::ReleaseMutex(self.mutex) };
    }

    #[cfg(not(windows))]
    fn drop(&mut self) {
        let (held, dropped) = &HELD;
        *held.lock().unwrap_or_else(|e| e.into_inner()) = false;
        dropped.notify_one();
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;
    use std::sync::atomic::{AtomicBool, Ordering};

    use super::*;

    const LONG: Duration = Duration::from_secs(30);

    /// Takes the lock, which no other test holds for long.
    fn take() -> SoftwareDrawGuard {
        let guard = lock(LONG).expect("a free lock");
        guard.expect("the system's mutex")
    }

    #[test]
    fn lock_times_out_while_held() {
        let held = take();
        let other = std::thread::spawn(|| lock(Duration::from_millis(20)).map(|g| g.is_some()));
        let taken = other.join().expect("the other thread ends");
        assert!(taken.is_err(), "another thread took a held lock");
        drop(held);
    }

    #[test]
    fn lock_waits_for_holder() {
        let held = take();
        let released = Arc::new(AtomicBool::new(false));
        let seen = released.clone();
        let (asking, asked) = std::sync::mpsc::channel();
        let other = std::thread::spawn(move || {
            asking.send(()).expect("the test waits");
            let taken = lock(LONG).is_ok_and(|g| g.is_some());
            (taken, seen.load(Ordering::SeqCst))
        });
        // Released only once the other thread is about to ask, so it asks while the lock
        // is held.
        asked.recv().expect("the other thread starts");
        std::thread::sleep(Duration::from_millis(50));
        released.store(true, Ordering::SeqCst);
        drop(held);
        let (taken, after_release) = other.join().expect("the other thread ends");
        assert!(taken, "the other thread never took the lock");
        assert!(after_release, "another thread took a held lock");
    }
}
