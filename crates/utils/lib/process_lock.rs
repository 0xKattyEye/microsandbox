//! Process-held cross-platform file locks.

use std::fs::{File, OpenOptions};
use std::io;
#[cfg(unix)]
use std::os::fd::AsRawFd;
#[cfg(unix)]
use std::os::unix::fs::OpenOptionsExt;
#[cfg(windows)]
use std::os::windows::io::AsRawHandle;
use std::path::Path;

#[cfg(windows)]
use windows_sys::Win32::Foundation::{ERROR_IO_PENDING, ERROR_LOCK_VIOLATION, HANDLE};
#[cfg(windows)]
use windows_sys::Win32::Storage::FileSystem::{
    LOCKFILE_EXCLUSIVE_LOCK, LOCKFILE_FAIL_IMMEDIATELY, LockFileEx, UnlockFileEx,
};
#[cfg(windows)]
use windows_sys::Win32::System::IO::OVERLAPPED;

//--------------------------------------------------------------------------------------------------
// Functions
//--------------------------------------------------------------------------------------------------

/// Locks an immutable descriptor without locking its readable byte range on Windows.
/// Closing the file releases the marker; callers must not call `unlock` for this lock.
pub fn lock_descriptor(file: &File, exclusive: bool, nonblocking: bool) -> io::Result<bool> {
    #[cfg(unix)]
    {
        if exclusive {
            lock_exclusive_inner(file, nonblocking)
        } else {
            lock_shared_inner(file, nonblocking)
        }
    }
    #[cfg(windows)]
    {
        // Windows byte locks affect I/O through other handles, unlike flock. Reserve a
        // marker beyond any descriptor payload so cooperating readers can still read JSON.
        let mut overlapped: OVERLAPPED = unsafe { std::mem::zeroed() };
        overlapped.Anonymous.Anonymous.Offset = u32::MAX - 1;
        overlapped.Anonymous.Anonymous.OffsetHigh = u32::MAX;
        let flags = if exclusive {
            LOCKFILE_EXCLUSIVE_LOCK
        } else {
            0
        } | if nonblocking {
            LOCKFILE_FAIL_IMMEDIATELY
        } else {
            0
        };
        let result = unsafe {
            LockFileEx(
                file.as_raw_handle() as HANDLE,
                flags,
                0,
                1,
                0,
                &mut overlapped,
            )
        };
        if result != 0 {
            return Ok(true);
        }
        let error = io::Error::last_os_error();
        if nonblocking
            && matches!(error.raw_os_error(), Some(code) if code as u32 == ERROR_LOCK_VIOLATION || code as u32 == ERROR_IO_PENDING)
        {
            return Ok(false);
        }
        Err(error)
    }
}

/// Opens or creates an owner-only lock file without truncating it.
pub fn open_lock_file(path: &Path) -> io::Result<File> {
    open_lock_file_with(path, true, false)
}

/// Opens an existing lock file without creating a missing path.
pub fn open_existing_lock_file(path: &Path) -> io::Result<File> {
    open_lock_file_with(path, false, false)
}

/// Creates a new lock file and fails if the path already exists.
pub fn create_new_lock_file(path: &Path) -> io::Result<File> {
    open_lock_file_with(path, false, true)
}

/// Acquires an exclusive process-held lock, blocking until it becomes available.
pub fn lock_exclusive(file: &File) -> io::Result<()> {
    lock_exclusive_inner(file, false).map(|_| ())
}

/// Pins immutable data against cooperative exclusive eviction until the file closes.
pub fn lock_shared(file: &File) -> io::Result<()> {
    lock_shared_inner(file, false).map(|_| ())
}

/// Attempts to acquire a shared process-held lock without blocking.
///
/// Returns `Ok(false)` only when another process currently owns an exclusive lock.
pub fn try_lock_shared(file: &File) -> io::Result<bool> {
    lock_shared_inner(file, true)
}

#[cfg(unix)]
fn flock_with_retry(file: &File, operation: libc::c_int, nonblocking: bool) -> io::Result<bool> {
    loop {
        if unsafe { libc::flock(file.as_raw_fd(), operation) } == 0 {
            return Ok(true);
        }
        let error = io::Error::last_os_error();
        if error.kind() == io::ErrorKind::Interrupted {
            continue;
        }
        if nonblocking
            && matches!(
                error.raw_os_error(),
                Some(code) if code == libc::EWOULDBLOCK || code == libc::EAGAIN
            )
        {
            return Ok(false);
        }
        return Err(error);
    }
}

#[cfg(unix)]
fn lock_shared_inner(file: &File, nonblocking: bool) -> io::Result<bool> {
    let operation = if nonblocking {
        libc::LOCK_SH | libc::LOCK_NB
    } else {
        libc::LOCK_SH
    };
    flock_with_retry(file, operation, nonblocking)
}

#[cfg(windows)]
fn lock_shared_inner(file: &File, nonblocking: bool) -> io::Result<bool> {
    let mut overlapped: OVERLAPPED = unsafe { std::mem::zeroed() };
    let flags = if nonblocking {
        LOCKFILE_FAIL_IMMEDIATELY
    } else {
        0
    };
    let result = unsafe {
        LockFileEx(
            file.as_raw_handle() as HANDLE,
            flags,
            0,
            u32::MAX,
            u32::MAX,
            &mut overlapped,
        )
    };
    if result != 0 {
        return Ok(true);
    }

    let error = io::Error::last_os_error();
    if nonblocking
        && matches!(
            error.raw_os_error(),
            Some(code) if code as u32 == ERROR_LOCK_VIOLATION || code as u32 == ERROR_IO_PENDING
        )
    {
        return Ok(false);
    }
    Err(error)
}

/// Attempts to acquire an exclusive process-held lock without blocking.
///
/// Returns `Ok(false)` only when another process currently owns the lock.
pub fn try_lock_exclusive(file: &File) -> io::Result<bool> {
    lock_exclusive_inner(file, true)
}

/// Releases an exclusive process-held lock.
pub fn unlock(file: &File) -> io::Result<()> {
    #[cfg(unix)]
    flock_with_retry(file, libc::LOCK_UN, false)?;

    #[cfg(windows)]
    {
        let mut overlapped: OVERLAPPED = unsafe { std::mem::zeroed() };
        let result = unsafe {
            UnlockFileEx(
                file.as_raw_handle() as HANDLE,
                0,
                u32::MAX,
                u32::MAX,
                &mut overlapped,
            )
        };
        if result == 0 {
            return Err(io::Error::last_os_error());
        }
    }

    Ok(())
}

#[cfg(unix)]
fn lock_exclusive_inner(file: &File, nonblocking: bool) -> io::Result<bool> {
    let operation = if nonblocking {
        libc::LOCK_EX | libc::LOCK_NB
    } else {
        libc::LOCK_EX
    };
    flock_with_retry(file, operation, nonblocking)
}

fn open_lock_file_with(path: &Path, create: bool, create_new: bool) -> io::Result<File> {
    let mut options = OpenOptions::new();
    options
        .create(create)
        .create_new(create_new)
        .truncate(false)
        .read(true)
        .write(true);
    #[cfg(unix)]
    options.mode(0o600).custom_flags(libc::O_NOFOLLOW);
    options.open(path)
}

#[cfg(windows)]
fn lock_exclusive_inner(file: &File, nonblocking: bool) -> io::Result<bool> {
    let mut overlapped: OVERLAPPED = unsafe { std::mem::zeroed() };
    let flags = LOCKFILE_EXCLUSIVE_LOCK
        | if nonblocking {
            LOCKFILE_FAIL_IMMEDIATELY
        } else {
            0
        };
    let result = unsafe {
        LockFileEx(
            file.as_raw_handle() as HANDLE,
            flags,
            0,
            u32::MAX,
            u32::MAX,
            &mut overlapped,
        )
    };
    if result != 0 {
        return Ok(true);
    }

    let error = io::Error::last_os_error();
    if nonblocking
        && matches!(
            error.raw_os_error(),
            Some(code) if code as u32 == ERROR_LOCK_VIOLATION || code as u32 == ERROR_IO_PENDING
        )
    {
        return Ok(false);
    }
    Err(error)
}

//--------------------------------------------------------------------------------------------------
// Tests
//--------------------------------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn process_lock_is_exclusive_and_reusable() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("lease.lock");
        let first = open_lock_file(&path).unwrap();
        let second = open_lock_file(&path).unwrap();

        assert!(try_lock_exclusive(&first).unwrap());
        assert!(!try_lock_exclusive(&second).unwrap());
        unlock(&first).unwrap();
        assert!(try_lock_exclusive(&second).unwrap());
    }

    #[test]
    fn shared_locks_are_compatible_and_exclude_writers() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("lease.lock");
        let first_reader = open_lock_file(&path).unwrap();
        let second_reader = open_lock_file(&path).unwrap();
        let writer = open_lock_file(&path).unwrap();

        assert!(try_lock_shared(&first_reader).unwrap());
        assert!(try_lock_shared(&second_reader).unwrap());
        assert!(!try_lock_exclusive(&writer).unwrap());
        unlock(&first_reader).unwrap();
        assert!(!try_lock_exclusive(&writer).unwrap());
        unlock(&second_reader).unwrap();
        assert!(try_lock_exclusive(&writer).unwrap());
    }

    #[cfg(unix)]
    #[test]
    fn lock_exclusive_retries_after_eintr() {
        use std::sync::{
            Arc, Mutex,
            atomic::{AtomicBool, AtomicUsize, Ordering},
            mpsc,
        };
        use std::time::Duration;

        static SIGUSR1_COUNT: AtomicUsize = AtomicUsize::new(0);
        static HANDLER_LOCK: Mutex<()> = Mutex::new(());

        extern "C" fn handle_sigusr1(_sig: libc::c_int) {
            SIGUSR1_COUNT.fetch_add(1, Ordering::Relaxed);
        }

        struct RestoreSigaction(libc::sigaction);
        impl Drop for RestoreSigaction {
            fn drop(&mut self) {
                unsafe {
                    libc::sigaction(libc::SIGUSR1, &self.0, std::ptr::null_mut());
                }
            }
        }

        let _guard = HANDLER_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let _restore = unsafe {
            let mut new_action: libc::sigaction = std::mem::zeroed();
            new_action.sa_sigaction = handle_sigusr1 as *const () as usize;
            new_action.sa_flags = 0;
            libc::sigemptyset(&mut new_action.sa_mask);

            let mut old_action: libc::sigaction = std::mem::zeroed();
            assert_eq!(
                libc::sigaction(libc::SIGUSR1, &new_action, &mut old_action),
                0,
                "install SIGUSR1 handler: {}",
                io::Error::last_os_error()
            );
            RestoreSigaction(old_action)
        };

        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("eintr.lock");
        let holder = open_lock_file(&path).unwrap();
        let waiter = open_lock_file(&path).unwrap();
        lock_exclusive(&holder).unwrap();

        let done = Arc::new(AtomicBool::new(false));
        let done_worker = Arc::clone(&done);
        let before_signals = SIGUSR1_COUNT.load(Ordering::Relaxed);
        let (tid_tx, tid_rx) = mpsc::channel();
        let (entered_tx, entered_rx) = mpsc::channel();

        let worker = std::thread::spawn(move || {
            let tid = unsafe { libc::pthread_self() };
            tid_tx.send(tid).unwrap();
            entered_tx.send(()).unwrap();
            let result = lock_exclusive(&waiter);
            done_worker.store(true, Ordering::Release);
            result
        });

        let worker_tid = tid_rx.recv().unwrap();
        entered_rx.recv().unwrap();

        std::thread::sleep(Duration::from_millis(15));
        for _ in 0..100 {
            if done.load(Ordering::Acquire) {
                break;
            }
            let rc = unsafe { libc::pthread_kill(worker_tid, libc::SIGUSR1) };
            if rc != 0 {
                break;
            }
            std::thread::sleep(Duration::from_millis(5));
            if SIGUSR1_COUNT.load(Ordering::Relaxed) >= before_signals + 3 {
                std::thread::sleep(Duration::from_millis(15));
                break;
            }
        }

        let delivered = SIGUSR1_COUNT
            .load(Ordering::Relaxed)
            .saturating_sub(before_signals);
        unlock(&holder).unwrap();
        let result = worker.join().unwrap();

        assert!(
            delivered >= 1,
            "expected at least one SIGUSR1 to be delivered while waiting for flock"
        );
        assert!(
            result.is_ok(),
            "lock_exclusive must retry EINTR instead of failing: {result:?}"
        );
    }

    #[test]
    fn lock_descriptor_shared_nonblocking_returns_false_when_exclusively_locked() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("descriptor.lock");
        let holder = open_lock_file(&path).unwrap();
        let reader = open_lock_file(&path).unwrap();

        assert!(lock_descriptor(&holder, true, true).unwrap());

        let (tx, rx) = std::sync::mpsc::channel();
        let worker = std::thread::spawn(move || {
            let res = lock_descriptor(&reader, false, true);
            let _ = tx.send(res);
        });

        let result = rx.recv_timeout(std::time::Duration::from_millis(500));
        unlock(&holder).unwrap();
        worker.join().unwrap();

        let acquired = result
            .expect(
                "nonblocking shared lock_descriptor must not block while exclusive lock is held",
            )
            .unwrap();
        assert!(!acquired);
    }
}
