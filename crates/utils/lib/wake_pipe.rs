//! Cross-platform wake notification.
//!
//! Works on both Linux and macOS (unlike `eventfd` which is Linux-only).
//! The write end signals, the read end is pollable via `epoll`/`kqueue`/`poll`.

#[cfg(unix)]
use std::os::fd::{AsRawFd, FromRawFd, OwnedFd, RawFd};
#[cfg(windows)]
use std::os::windows::io::RawHandle;
use std::time::Duration;
#[cfg(unix)]
use std::time::Instant;
#[cfg(windows)]
use windows_sys::Win32::Foundation::{
    CloseHandle, HANDLE, WAIT_FAILED, WAIT_OBJECT_0, WAIT_TIMEOUT,
};
#[cfg(windows)]
use windows_sys::Win32::System::Threading::{
    CreateEventW, ResetEvent, SetEvent, WaitForSingleObject,
};

//--------------------------------------------------------------------------------------------------
// Types
//--------------------------------------------------------------------------------------------------

/// Cross-platform wake notification.
///
/// On Unix, the write end signals and the read end is pollable via
/// `epoll`/`kqueue`/`poll`. On Windows, wakeups are coalesced behind a
/// manual-reset event for code that needs a blocking wait.
#[cfg(unix)]
pub struct WakePipe {
    read_fd: OwnedFd,
    write_fd: OwnedFd,
}

/// Cross-platform wake notification.
///
/// Windows wakeups are coalesced behind a manual-reset event. Multiple
/// [`wake`](Self::wake) calls before [`drain`](Self::drain) still represent one
/// readable/ready state, matching the Unix pipe behavior needed by queue
/// wakeups.
#[cfg(windows)]
pub struct WakePipe {
    handle: HANDLE,
    async_wake: tokio::sync::Notify,
}

//--------------------------------------------------------------------------------------------------
// Methods
//--------------------------------------------------------------------------------------------------

impl WakePipe {
    /// Create a new wake pipe.
    ///
    /// Both ends are set to non-blocking and close-on-exec.
    #[cfg(unix)]
    pub fn new() -> Self {
        let mut fds = [0i32; 2];

        // SAFETY: pipe() is a standard POSIX call. We check the return value
        // and immediately wrap the raw fds in OwnedFd for RAII cleanup.
        let ret = unsafe { libc::pipe(fds.as_mut_ptr()) };
        assert!(
            ret == 0,
            "pipe() failed: {}",
            std::io::Error::last_os_error()
        );

        // Set non-blocking and close-on-exec on both ends.
        // SAFETY: fds are valid open file descriptors from the pipe() call above.
        unsafe {
            set_nonblock_cloexec(fds[0]);
            set_nonblock_cloexec(fds[1]);
        }

        Self {
            // SAFETY: fds are valid and not owned by anything else yet.
            read_fd: unsafe { OwnedFd::from_raw_fd(fds[0]) },
            write_fd: unsafe { OwnedFd::from_raw_fd(fds[1]) },
        }
    }

    /// Create a new wake primitive.
    #[cfg(windows)]
    pub fn new() -> Self {
        let handle = unsafe { CreateEventW(std::ptr::null(), 1, 0, std::ptr::null()) };
        if handle.is_null() {
            panic!("CreateEventW failed: {}", std::io::Error::last_os_error());
        }
        Self {
            handle,
            async_wake: tokio::sync::Notify::new(),
        }
    }

    /// Signal the reader. Safe to call from any thread, multiple times.
    ///
    /// Writes a single byte. If the pipe buffer is full the write is silently
    /// dropped — the reader will still wake because there are unread bytes.
    #[cfg(unix)]
    pub fn wake(&self) {
        // SAFETY: write_fd is a valid, non-blocking file descriptor.
        // Writing 1 byte to a pipe is atomic on all POSIX systems.
        unsafe {
            libc::write(self.write_fd.as_raw_fd(), [1u8].as_ptr().cast(), 1);
        }
    }

    /// Signal the reader. Safe to call from any thread, multiple times.
    #[cfg(windows)]
    pub fn wake(&self) {
        unsafe {
            SetEvent(self.handle);
        }
        // Keep an async permit even when the reader has not started waiting yet.
        // Native waiters still use the manual-reset event independently.
        self.async_wake.notify_one();
    }

    /// Wait asynchronously for a wake without occupying a blocking worker.
    ///
    /// Intended for one async queue reader. Signals coalesce into one permit;
    /// dropping this future is cancellation-safe. This does not drain the native
    /// event: drain it before inspecting the queue, just as with a blocking wait.
    /// Native drains do not consume async permits, so a reader must tolerate a
    /// notification whose queued work has already been consumed.
    #[cfg(windows)]
    pub async fn notified(&self) {
        self.async_wake.notified().await;
    }

    /// Drain all pending wake signals. Call after processing to reset the
    /// pipe for the next edge-triggered notification.
    #[cfg(unix)]
    pub fn drain(&self) {
        let mut buf = [0u8; 512];
        loop {
            // SAFETY: read_fd is a valid, non-blocking file descriptor.
            let n =
                unsafe { libc::read(self.read_fd.as_raw_fd(), buf.as_mut_ptr().cast(), buf.len()) };
            if n <= 0 {
                break;
            }
        }
    }

    /// Drain all pending wake signals.
    #[cfg(windows)]
    pub fn drain(&self) {
        unsafe {
            ResetEvent(self.handle);
        }
    }

    /// Block until the wake primitive is signaled or the timeout expires.
    ///
    /// Returns `true` if the primitive was signaled and `false` on timeout.
    pub fn wait_timeout(&self, timeout: Duration) -> bool {
        wait_timeout(self, timeout)
    }

    /// File descriptor for `epoll`/`kqueue`/`poll(2)` registration.
    ///
    /// Becomes readable when [`wake()`](Self::wake) has been called.
    #[cfg(unix)]
    pub fn as_raw_fd(&self) -> RawFd {
        self.read_fd.as_raw_fd()
    }

    /// Clone the pollable read end for an independently owned registration.
    #[cfg(unix)]
    pub fn try_clone_read_fd(&self) -> std::io::Result<OwnedFd> {
        self.read_fd.try_clone()
    }

    /// Waitable handle for Windows wait APIs.
    #[cfg(windows)]
    pub fn as_raw_handle(&self) -> RawHandle {
        self.handle as RawHandle
    }
}

//--------------------------------------------------------------------------------------------------
// Trait Implementations
//--------------------------------------------------------------------------------------------------

impl Default for WakePipe {
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(windows)]
unsafe impl Send for WakePipe {}

#[cfg(windows)]
unsafe impl Sync for WakePipe {}

#[cfg(windows)]
impl Drop for WakePipe {
    fn drop(&mut self) {
        unsafe {
            CloseHandle(self.handle);
        }
    }
}

//--------------------------------------------------------------------------------------------------
// Functions
//--------------------------------------------------------------------------------------------------

/// Set `O_NONBLOCK` and `FD_CLOEXEC` on a file descriptor.
///
/// # Safety
///
/// `fd` must be a valid, open file descriptor.
#[cfg(unix)]
unsafe fn set_nonblock_cloexec(fd: RawFd) {
    unsafe {
        // Set non-blocking.
        let flags = libc::fcntl(fd, libc::F_GETFL);
        assert!(
            flags >= 0,
            "fcntl(F_GETFL) failed: {}",
            std::io::Error::last_os_error()
        );
        let ret = libc::fcntl(fd, libc::F_SETFL, flags | libc::O_NONBLOCK);
        assert!(
            ret >= 0,
            "fcntl(F_SETFL) failed: {}",
            std::io::Error::last_os_error()
        );

        // Set close-on-exec.
        let flags = libc::fcntl(fd, libc::F_GETFD);
        assert!(
            flags >= 0,
            "fcntl(F_GETFD) failed: {}",
            std::io::Error::last_os_error()
        );
        let ret = libc::fcntl(fd, libc::F_SETFD, flags | libc::FD_CLOEXEC);
        assert!(
            ret >= 0,
            "fcntl(F_SETFD) failed: {}",
            std::io::Error::last_os_error()
        );
    }
}

#[cfg(unix)]
enum PollOutcome {
    Ready,
    TimedOut,
    Interrupted,
    Error,
}

#[cfg(unix)]
fn wait_timeout(pipe: &WakePipe, timeout: Duration) -> bool {
    poll_fd_readable_timeout(pipe.as_raw_fd(), timeout)
}

#[cfg(unix)]
fn poll_fd_readable_once(fd: RawFd, timeout_ms: i32) -> PollOutcome {
    let mut pfd = libc::pollfd {
        fd,
        events: libc::POLLIN,
        revents: 0,
    };
    // SAFETY: pfd is a valid stack-allocated pollfd.
    let ret = unsafe { libc::poll(&mut pfd, 1, timeout_ms) };
    if ret > 0 {
        return if pfd.revents & libc::POLLIN != 0 {
            PollOutcome::Ready
        } else {
            PollOutcome::Error
        };
    }
    if ret == 0 {
        return PollOutcome::TimedOut;
    }

    let errno = std::io::Error::last_os_error();
    if errno.raw_os_error() == Some(libc::EINTR) {
        PollOutcome::Interrupted
    } else {
        PollOutcome::Error
    }
}

#[cfg(unix)]
fn poll_fd_readable_timeout(fd: RawFd, timeout: Duration) -> bool {
    if timeout.is_zero() {
        return matches!(poll_fd_readable_once(fd, 0), PollOutcome::Ready);
    }

    let deadline = Instant::now().checked_add(timeout);
    loop {
        let slice_ms = match deadline {
            Some(deadline) => {
                let now = Instant::now();
                if now >= deadline {
                    return false;
                }
                let remaining = deadline.saturating_duration_since(now);
                let ms = remaining.as_nanos().div_ceil(1_000_000);
                ms.min(i32::MAX as u128) as i32
            }
            None => i32::MAX,
        };

        match poll_fd_readable_once(fd, slice_ms) {
            PollOutcome::Ready => return true,
            PollOutcome::TimedOut => {
                if deadline.is_some_and(|d| Instant::now() >= d) {
                    return false;
                }
            }
            PollOutcome::Interrupted => {}
            PollOutcome::Error => return false,
        }
    }
}

#[cfg(windows)]
fn wait_timeout(pipe: &WakePipe, timeout: Duration) -> bool {
    let timeout_ms = timeout.as_millis().min(u32::MAX as u128) as u32;
    let result = unsafe { WaitForSingleObject(pipe.handle, timeout_ms) };
    match result {
        WAIT_OBJECT_0 => true,
        WAIT_TIMEOUT | WAIT_FAILED => false,
        _ => false,
    }
}

//--------------------------------------------------------------------------------------------------
// Tests
//--------------------------------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    #[cfg(windows)]
    #[test]
    fn async_wake_survives_cancellation_and_native_drain() {
        use std::future::Future;
        use std::sync::Arc;
        use std::sync::atomic::{AtomicBool, Ordering};
        use std::task::{Context, Poll, Wake, Waker};

        struct Flag(AtomicBool);
        impl Wake for Flag {
            fn wake(self: Arc<Self>) {
                self.0.store(true, Ordering::SeqCst);
            }
        }

        let flag = Arc::new(Flag(AtomicBool::new(false)));
        let waker = Waker::from(flag.clone());
        let mut context = Context::from_waker(&waker);
        let pipe = WakePipe::new();

        // Pre-registration wakes coalesce, and a native drain cannot steal the
        // async notification. Neither waiting mechanism consumes the other's signal.
        pipe.wake();
        pipe.wake();
        pipe.drain();
        assert_eq!(
            Box::pin(pipe.notified()).as_mut().poll(&mut context),
            Poll::Ready(())
        );
        let mut cancelled = Box::pin(pipe.notified());
        assert!(cancelled.as_mut().poll(&mut context).is_pending());
        drop(cancelled);

        let mut waiting = Box::pin(pipe.notified());
        assert!(waiting.as_mut().poll(&mut context).is_pending());
        pipe.wake();
        assert!(flag.0.load(Ordering::SeqCst));
        // Cancellation after notification must also leave the permit available.
        drop(waiting);
        assert_eq!(
            Box::pin(pipe.notified()).as_mut().poll(&mut context),
            Poll::Ready(())
        );
        assert!(pipe.wait_timeout(Duration::ZERO));
        pipe.drain();
        assert!(
            Box::pin(pipe.notified())
                .as_mut()
                .poll(&mut context)
                .is_pending()
        );

        // Repeated waits exercise reset/wake ordering without periodic polling.
        for _ in 0..100 {
            let mut waiting = Box::pin(pipe.notified());
            assert!(waiting.as_mut().poll(&mut context).is_pending());
            pipe.wake();
            assert!(waiting.as_mut().poll(&mut context).is_ready());
            pipe.drain();
        }
    }

    #[test]
    fn wake_and_drain() {
        let pipe = WakePipe::new();
        // Initially no data — drain is a no-op.
        pipe.drain();

        // Wake then drain.
        pipe.wake();
        pipe.wake();
        pipe.drain();

        // After drain, another wake should work.
        pipe.wake();
        pipe.drain();
    }

    #[cfg(unix)]
    #[test]
    fn fd_is_valid() {
        let pipe = WakePipe::new();
        let fd = pipe.as_raw_fd();
        assert!(fd >= 0);
    }

    #[test]
    fn wait_timeout_observes_wake() {
        let pipe = WakePipe::new();

        assert!(!pipe.wait_timeout(Duration::from_millis(1)));
        pipe.wake();
        assert!(pipe.wait_timeout(Duration::from_secs(1)));
        pipe.drain();
        assert!(!pipe.wait_timeout(Duration::from_millis(1)));
    }

    #[cfg(unix)]
    #[test]
    fn wait_timeout_does_not_reset_deadline_on_eintr() {
        use std::sync::{
            Arc, Mutex,
            atomic::{AtomicBool, AtomicUsize, Ordering},
        };
        use std::time::Instant;

        static SIGUSR2_COUNT: AtomicUsize = AtomicUsize::new(0);
        static HANDLER_LOCK: Mutex<()> = Mutex::new(());

        extern "C" fn handle_sigusr2(_sig: libc::c_int) {
            SIGUSR2_COUNT.fetch_add(1, Ordering::Relaxed);
        }

        struct RestoreSigaction(libc::sigaction);
        impl Drop for RestoreSigaction {
            fn drop(&mut self) {
                unsafe {
                    libc::sigaction(libc::SIGUSR2, &self.0, std::ptr::null_mut());
                }
            }
        }

        let _guard = HANDLER_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let _restore = unsafe {
            let mut new_action: libc::sigaction = std::mem::zeroed();
            new_action.sa_sigaction = handle_sigusr2 as *const () as usize;
            new_action.sa_flags = 0;
            libc::sigemptyset(&mut new_action.sa_mask);

            let mut old_action: libc::sigaction = std::mem::zeroed();
            assert_eq!(
                libc::sigaction(libc::SIGUSR2, &new_action, &mut old_action),
                0,
                "install SIGUSR2 handler: {}",
                std::io::Error::last_os_error()
            );
            RestoreSigaction(old_action)
        };

        let pipe = WakePipe::new();
        let stop = Arc::new(AtomicBool::new(false));
        let stop_worker = Arc::clone(&stop);
        let target_tid = unsafe { libc::pthread_self() };
        let before = SIGUSR2_COUNT.load(Ordering::Relaxed);

        let signaler = std::thread::spawn(move || {
            for _ in 0..12 {
                if stop_worker.load(Ordering::Acquire) {
                    break;
                }
                std::thread::sleep(Duration::from_millis(20));
                if stop_worker.load(Ordering::Acquire) {
                    break;
                }
                let rc = unsafe { libc::pthread_kill(target_tid, libc::SIGUSR2) };
                if rc != 0 {
                    break;
                }
            }
        });

        let start = Instant::now();
        let woken = pipe.wait_timeout(Duration::from_millis(80));
        let elapsed = start.elapsed();

        stop.store(true, Ordering::Release);
        signaler.join().unwrap();

        let delivered = SIGUSR2_COUNT.load(Ordering::Relaxed).saturating_sub(before);

        assert!(!woken);
        assert!(
            delivered >= 2,
            "expected periodic SIGUSR2 signals during wait_timeout, got {delivered}"
        );
        assert!(
            elapsed < Duration::from_millis(160),
            "wait_timeout(80ms) should honor its deadline under EINTR, took {elapsed:?}"
        );
    }
}
