//! Unix metadata and pinned-file operations for owned directory generations.

use std::{
    ffi::{CString, OsString},
    fs::{self, File, OpenOptions},
    io,
    os::{
        fd::AsRawFd,
        unix::{
            ffi::{OsStrExt, OsStringExt},
            fs::{FileExt, MetadataExt, OpenOptionsExt, PermissionsExt},
        },
    },
    path::Path,
};

use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use super::{OwnedDirectoryPayload, invalid};

//--------------------------------------------------------------------------------------------------
// Constants
//--------------------------------------------------------------------------------------------------

const MAX_XATTR_BYTES: usize = 1024 * 1024;

//--------------------------------------------------------------------------------------------------
// Types
//--------------------------------------------------------------------------------------------------

pub(super) type FileIdentity = (u64, u64);

#[derive(Clone, Debug, Serialize, Deserialize)]
pub(super) struct ObjectMetadata {
    mode: u32,
    accessed: (i64, i64),
    modified: (i64, i64),
    xattrs: Vec<(Vec<u8>, Vec<u8>)>,
    symlink: bool,
}

//--------------------------------------------------------------------------------------------------
// Functions
//--------------------------------------------------------------------------------------------------

pub(super) fn open_nofollow(path: &Path, directory: bool) -> io::Result<File> {
    if directory {
        open_nofollow_dir(path)
    } else {
        OpenOptions::new()
            .read(true)
            .custom_flags(libc::O_CLOEXEC | libc::O_NOFOLLOW | libc::O_NONBLOCK)
            .open(path)
    }
}

pub(super) fn open_nofollow_dir(path: &Path) -> io::Result<File> {
    OpenOptions::new()
        .read(true)
        .custom_flags(libc::O_CLOEXEC | libc::O_NOFOLLOW | libc::O_DIRECTORY)
        .open(path)
}

pub(super) fn open_nofollow_regular(path: &Path) -> io::Result<File> {
    OpenOptions::new()
        .read(true)
        .custom_flags(libc::O_CLOEXEC | libc::O_NOFOLLOW | libc::O_NONBLOCK)
        .open(path)
}

pub(super) fn file_identity(_file: &File, metadata: &fs::Metadata) -> io::Result<FileIdentity> {
    Ok((metadata.dev(), metadata.ino()))
}

pub(super) fn symlink_identity(metadata: &fs::Metadata) -> io::Result<FileIdentity> {
    // The caller used lstat, so this identifies the link itself rather than its target.
    Ok((metadata.dev(), metadata.ino()))
}

pub(super) fn stamp(file: &File) -> io::Result<(u64, u64, u64, i64, i64, i64, i64)> {
    Ok(stamp_from_metadata(&file.metadata()?))
}

pub(super) fn stamp_from_metadata(metadata: &fs::Metadata) -> (u64, u64, u64, i64, i64, i64, i64) {
    (
        metadata.dev(),
        metadata.ino(),
        metadata.len(),
        metadata.mtime(),
        metadata.mtime_nsec(),
        metadata.ctime(),
        metadata.ctime_nsec(),
    )
}

pub(super) fn path_bytes(path: &Path) -> io::Result<Vec<u8>> {
    Ok(path.as_os_str().as_bytes().to_vec())
}

pub(super) fn component(bytes: &[u8]) -> io::Result<OsString> {
    Ok(OsString::from_vec(bytes.to_vec()))
}

pub(super) fn validate_component(_bytes: &[u8]) -> io::Result<()> {
    Ok(())
}

pub(super) fn skip_entry(_name: &std::ffi::OsStr) -> bool {
    false
}

pub(super) fn symlink(target: &[u8], destination: &Path) -> io::Result<()> {
    std::os::unix::fs::symlink(OsString::from_vec(target.to_vec()), destination)
}

pub(super) fn hardlink(source: &Path, destination: &Path) -> io::Result<()> {
    let source = CString::new(source.as_os_str().as_bytes()).map_err(invalid)?;
    let destination = CString::new(destination.as_os_str().as_bytes()).map_err(invalid)?;
    // Explicit flags=0 preserves a symlink inode. Never follow a target that may name
    // an unrelated guest path or lie outside this privately constructed namespace.
    if unsafe {
        libc::linkat(
            libc::AT_FDCWD,
            source.as_ptr(),
            libc::AT_FDCWD,
            destination.as_ptr(),
            0,
        )
    } < 0
    {
        return Err(io::Error::last_os_error());
    }
    Ok(())
}

pub(super) fn file_metadata(
    file: &File,
    pinned: &fs::Metadata,
    _root: &Path,
    _path: Option<&Path>,
) -> io::Result<ObjectMetadata> {
    let xattrs = read_xattrs(file.as_raw_fd(), None)?;
    // Virtual special files are ordinary host files with an override type. Existing live
    // passthrough checkpoints do not reconstruct special sessions, so refuse them explicitly.
    if let Some((_, bytes)) = xattrs
        .iter()
        .find(|(name, _)| name == b"user.msb.override_stat")
    {
        if bytes.len() != 20 || bytes[0] != 1 {
            return Err(invalid("invalid guest metadata overlay"));
        }
        let mode = u32::from_ne_bytes(bytes[12..16].try_into().unwrap()) & 0o170000;
        if !matches!(mode, 0o100000 | 0o040000 | 0o120000) {
            return Err(io::Error::new(
                io::ErrorKind::Unsupported,
                "owned checkpoint cannot capture virtual special objects",
            ));
        }
    }
    Ok(metadata_value(pinned, xattrs, false))
}

pub(super) fn path_metadata(
    _root: &Path,
    path: &Path,
    symlink: bool,
) -> io::Result<ObjectMetadata> {
    let metadata = fs::symlink_metadata(path)?;
    let path = CString::new(path.as_os_str().as_bytes()).map_err(invalid)?;
    Ok(metadata_value(
        &metadata,
        read_xattrs(-1, Some(&path))?,
        symlink,
    ))
}

fn metadata_value(
    metadata: &fs::Metadata,
    xattrs: Vec<(Vec<u8>, Vec<u8>)>,
    symlink: bool,
) -> ObjectMetadata {
    ObjectMetadata {
        mode: metadata.mode() & 0o777,
        accessed: (metadata.atime(), metadata.atime_nsec()),
        modified: (metadata.mtime(), metadata.mtime_nsec()),
        xattrs,
        symlink,
    }
}

pub(super) fn validate_alias_metadata(_: &ObjectMetadata, _: &ObjectMetadata) -> io::Result<()> {
    // Unix xattrs are inode-scoped, so aliases cannot have divergent guest overlays.
    Ok(())
}

pub(super) fn validate_metadata(metadata: &ObjectMetadata) -> io::Result<()> {
    if metadata.mode & !0o777 != 0
        || !(0..1_000_000_000).contains(&metadata.accessed.1)
        || !(0..1_000_000_000).contains(&metadata.modified.1)
    {
        return Err(invalid("invalid owned metadata"));
    }
    let mut names = std::collections::BTreeSet::new();
    for (name, value) in &metadata.xattrs {
        if name.is_empty()
            || name.contains(&0)
            || name.len() > 255
            || !portable_xattr(name)
            || value.len() > MAX_XATTR_BYTES
            || !names.insert(name)
        {
            return Err(invalid("unsupported or invalid owned xattr"));
        }
        if name == b"user.msb.override_stat" {
            if value.len() != 20 || value[0] != 1 {
                return Err(invalid("invalid owned guest metadata overlay"));
            }
            let mode = u32::from_ne_bytes(value[12..16].try_into().unwrap()) & 0o170000;
            if !matches!(mode, 0o100000 | 0o040000 | 0o120000) {
                return Err(io::Error::new(
                    io::ErrorKind::Unsupported,
                    "owned checkpoint cannot restore virtual special objects",
                ));
            }
        }
    }
    Ok(())
}

pub(super) fn apply_metadata(
    _root: &Path,
    path: &Path,
    metadata: &ObjectMetadata,
) -> io::Result<()> {
    validate_metadata(metadata)?;
    let dest_metadata = fs::symlink_metadata(path)?;
    if dest_metadata.is_symlink() != metadata.symlink {
        return Err(invalid(
            "owned metadata object kind differs from destination",
        ));
    }
    let cpath = CString::new(path.as_os_str().as_bytes()).map_err(invalid)?;
    if !metadata.symlink {
        // Imported metadata must never remove the service's access or set host privilege bits.
        let is_directory = dest_metadata.is_dir();
        let desired_mode = metadata.mode | if is_directory { 0o700 } else { 0o600 };
        if (dest_metadata.mode() & 0o7777) != desired_mode {
            fs::set_permissions(path, fs::Permissions::from_mode(desired_mode))?;
        }
    }
    for (name, bytes) in &metadata.xattrs {
        let name = CString::new(name.as_slice()).map_err(invalid)?;
        #[cfg(target_os = "linux")]
        let result = unsafe {
            libc::lsetxattr(
                cpath.as_ptr(),
                name.as_ptr(),
                bytes.as_ptr().cast(),
                bytes.len(),
                0,
            )
        };
        #[cfg(target_os = "macos")]
        let result = unsafe {
            libc::setxattr(
                cpath.as_ptr(),
                name.as_ptr(),
                bytes.as_ptr().cast(),
                bytes.len(),
                0,
                libc::XATTR_NOFOLLOW,
            )
        };
        if result < 0 {
            return Err(io::Error::last_os_error());
        }
    }
    let times = [
        libc::timespec {
            tv_sec: metadata.accessed.0 as _,
            tv_nsec: metadata.accessed.1 as _,
        },
        libc::timespec {
            tv_sec: metadata.modified.0 as _,
            tv_nsec: metadata.modified.1 as _,
        },
    ];
    if unsafe {
        libc::utimensat(
            libc::AT_FDCWD,
            cpath.as_ptr(),
            times.as_ptr(),
            libc::AT_SYMLINK_NOFOLLOW,
        )
    } < 0
    {
        return Err(io::Error::last_os_error());
    }
    Ok(())
}

pub(super) fn set_guest_metadata(
    metadata: &mut ObjectMetadata,
    uid: u32,
    gid: u32,
    mode: u32,
    rdev: u32,
) -> io::Result<()> {
    if metadata.symlink {
        return Err(io::Error::new(
            io::ErrorKind::Unsupported,
            "cannot attach portable guest metadata to a host symlink",
        ));
    }
    let mut bytes = vec![1, 0, 0, 0];
    for value in [uid, gid, mode, rdev] {
        bytes.extend_from_slice(&value.to_ne_bytes());
    }
    metadata
        .xattrs
        .retain(|(name, _)| name != b"user.msb.override_stat");
    metadata
        .xattrs
        .push((b"user.msb.override_stat".to_vec(), bytes));
    metadata.xattrs.sort_by(|left, right| left.0.cmp(&right.0));
    Ok(())
}

/// Copy `source` into a brand-new private staging file at `destination`, streaming its SHA-256
/// digest and preserving sparse holes.
///
/// Returns `(payload, used_reflink)`. On copy-on-write filesystems (APFS, XFS/btrfs reflink),
/// clones blocks first, strips cloned xattrs, and hashes once. On non-reflink filesystems, reads
/// `source` once through `buffer`, hashes on the fly, coalesces contiguous non-zero 4 KiB runs
/// into single `pwrite` calls, hardens the open descriptor, and syncs it before closing.
pub(super) fn copy_detached_and_hash(
    source: &File,
    expected_len: u64,
    destination: &Path,
    buffer: &mut [u8],
    reflink_supported: &mut bool,
) -> io::Result<(OwnedDirectoryPayload, bool)> {
    if let Some(cloned) = try_reflink_to_new_file(source, destination, reflink_supported)? {
        clear_payload_metadata(destination)?;
        let payload = hash_file_with_buf(source, expected_len, buffer)?;
        cloned.sync_all()?;
        return Ok((payload, true));
    }

    let mut destination_file = OpenOptions::new()
        .read(true)
        .write(true)
        .create_new(true)
        .mode(0o600)
        .open(destination)?;
    let payload = sparse_copy_and_hash(source, &mut destination_file, expected_len, buffer, true)?;
    Ok((payload, false))
}

/// Copy a sealed payload at `source` into a brand-new materialized file at `destination` while
/// verifying its exact SHA-256 digest and length in a single pass (or after CoW clone).
pub(super) fn copy_and_verify(
    source_path: &Path,
    destination: &Path,
    expected: &OwnedDirectoryPayload,
    buffer: &mut [u8],
    reflink_supported: &mut bool,
) -> io::Result<()> {
    let source = open_nofollow(source_path, false)?;
    let before_meta = source.metadata()?;
    if !before_meta.is_file() {
        return Err(invalid("owned payload is not a regular file"));
    }
    let before = stamp_from_metadata(&before_meta);
    if before.2 != expected.bytes {
        return Err(invalid("owned payload integrity differs"));
    }

    if try_reflink_to_new_file(&source, destination, reflink_supported)?.is_some() {
        clear_payload_metadata(destination)?;
        verify_payload_with_buf(destination, expected, buffer)?;
        return Ok(());
    }

    let mut destination_file = OpenOptions::new()
        .read(true)
        .write(true)
        .create_new(true)
        .mode(0o600)
        .open(destination)?;
    let actual =
        sparse_copy_and_hash(&source, &mut destination_file, expected.bytes, buffer, true)?;
    if actual != *expected {
        return Err(invalid("owned payload integrity differs"));
    }
    if stamp(&source)? != before {
        return Err(invalid("owned payload changed during materialization"));
    }
    Ok(())
}

/// Compute the SHA-256 payload identity of an already-open regular file using `buffer`.
pub(super) fn hash_file_with_buf(
    file: &File,
    expected_len: u64,
    buffer: &mut [u8],
) -> io::Result<OwnedDirectoryPayload> {
    let mut digest = Sha256::new();
    let mut total = 0_u64;
    let mut offset = 0_u64;
    while offset < expected_len {
        let chunk_len = buffer.len().min((expected_len - offset) as usize);
        file.read_exact_at(&mut buffer[..chunk_len], offset)?;
        digest.update(&buffer[..chunk_len]);
        offset += chunk_len as u64;
        total = total
            .checked_add(chunk_len as u64)
            .ok_or_else(|| invalid("owned payload length overflow"))?;
    }
    if total != expected_len {
        return Err(invalid("owned payload changed while hashing"));
    }
    Ok(OwnedDirectoryPayload {
        digest: hex::encode(digest.finalize()),
        bytes: expected_len,
    })
}

pub(super) fn verify_payload_with_buf(
    path: &Path,
    expected: &OwnedDirectoryPayload,
    buffer: &mut [u8],
) -> io::Result<()> {
    if hash_payload_with_buf(path, buffer)? != *expected {
        return Err(invalid("owned payload integrity differs"));
    }
    Ok(())
}

pub(super) fn clear_payload_metadata(path: &Path) -> io::Result<()> {
    let file = open_nofollow(path, false)?;
    for (name, _) in read_xattrs(file.as_raw_fd(), None)? {
        let name = CString::new(name).map_err(invalid)?;
        #[cfg(target_os = "linux")]
        let result = unsafe { libc::fremovexattr(file.as_raw_fd(), name.as_ptr()) };
        #[cfg(target_os = "macos")]
        let result = unsafe { libc::fremovexattr(file.as_raw_fd(), name.as_ptr(), 0) };
        if result < 0 {
            return Err(io::Error::last_os_error());
        }
    }
    // macOS extended ACLs are separate from ordinary xattrs and survive a reflink.
    microsandbox_utils::private_file::harden(&file, false)
}

fn try_reflink_to_new_file(
    source: &File,
    destination: &Path,
    reflink_supported: &mut bool,
) -> io::Result<Option<File>> {
    if !*reflink_supported {
        return Ok(None);
    }
    #[cfg(target_os = "macos")]
    {
        let path = CString::new(destination.as_os_str().as_bytes()).map_err(invalid)?;
        if unsafe { libc::fclonefileat(source.as_raw_fd(), libc::AT_FDCWD, path.as_ptr(), 0) } == 0
        {
            return Ok(Some(OpenOptions::new().write(true).open(destination)?));
        }
        let error = io::Error::last_os_error();
        if matches!(
            error.raw_os_error(),
            Some(libc::ENOTSUP | libc::EXDEV | libc::EINVAL | libc::ENOSYS)
        ) {
            if !matches!(error.raw_os_error(), Some(libc::EXDEV)) {
                *reflink_supported = false;
            }
            return Ok(None);
        }
        Err(error)
    }
    #[cfg(target_os = "linux")]
    {
        let destination_file = OpenOptions::new()
            .read(true)
            .write(true)
            .create_new(true)
            .mode(0o600)
            .open(destination)?;
        if unsafe {
            libc::ioctl(
                destination_file.as_raw_fd(),
                libc::FICLONE,
                source.as_raw_fd(),
            )
        } == 0
        {
            return Ok(Some(destination_file));
        }
        let error = io::Error::last_os_error();
        drop(destination_file);
        let _ = fs::remove_file(destination);
        if matches!(
            error.raw_os_error(),
            Some(libc::EOPNOTSUPP | libc::EXDEV | libc::EINVAL | libc::ENOTTY | libc::ENOSYS)
        ) {
            // Only disable further probes for filesystem-level lack of reflink support, not EXDEV.
            if !matches!(error.raw_os_error(), Some(libc::EXDEV)) {
                *reflink_supported = false;
            }
            return Ok(None);
        }
        Err(error)
    }
    #[cfg(not(any(target_os = "linux", target_os = "macos")))]
    {
        let _ = (source, destination);
        *reflink_supported = false;
        Ok(None)
    }
}

fn sparse_copy_and_hash(
    source: &File,
    destination: &mut File,
    length: u64,
    buffer: &mut [u8],
    harden_destination: bool,
) -> io::Result<OwnedDirectoryPayload> {
    destination.set_len(length)?;
    let mut digest = Sha256::new();
    let mut offset = 0_u64;
    while offset < length {
        let size = buffer.len().min((length - offset) as usize);
        let slice = &mut buffer[..size];
        source.read_exact_at(slice, offset)?;
        digest.update(&*slice);
        write_nonzero_runs_coalesced(destination, slice, offset)?;
        offset += size as u64;
    }
    if harden_destination {
        microsandbox_utils::private_file::harden(destination, false)?;
    }
    destination.sync_all()?;
    Ok(OwnedDirectoryPayload {
        digest: hex::encode(digest.finalize()),
        bytes: length,
    })
}

/// Scan 4 KiB pages for non-zero content using word-wide comparisons and coalesce contiguous
/// non-zero page runs into single `pwrite` syscalls so holes stay unallocated without per-page
/// syscall amplification.
fn write_nonzero_runs_coalesced(
    destination: &File,
    buf: &[u8],
    base_offset: u64,
) -> io::Result<()> {
    let mut run_start: Option<usize> = None;
    let mut pos = 0;

    for chunk in buf.chunks(4096) {
        if chunk_is_nonzero(chunk) {
            if run_start.is_none() {
                run_start = Some(pos);
            }
        } else if let Some(start) = run_start.take() {
            write_all_at_checked(destination, &buf[start..pos], base_offset + start as u64)?;
        }
        pos += chunk.len();
    }

    if let Some(start) = run_start {
        write_all_at_checked(destination, &buf[start..pos], base_offset + start as u64)?;
    }
    Ok(())
}

#[inline]
fn chunk_is_nonzero(chunk: &[u8]) -> bool {
    #[cfg(target_endian = "little")]
    {
        const WORD: usize = std::mem::size_of::<usize>();
        let words = chunk.chunks_exact(WORD);
        let rem = words.remainder();
        for w in words {
            if usize::from_ne_bytes(w.try_into().unwrap()) != 0 {
                return true;
            }
        }
        for &b in rem {
            if b != 0 {
                return true;
            }
        }
        false
    }
    #[cfg(not(target_endian = "little"))]
    {
        chunk.iter().any(|&byte| byte != 0)
    }
}

#[inline]
fn write_all_at_checked(file: &File, mut data: &[u8], mut offset: u64) -> io::Result<()> {
    while !data.is_empty() {
        let written = file.write_at(data, offset)?;
        if written == 0 {
            return Err(io::Error::new(
                io::ErrorKind::WriteZero,
                "owned sparse copy made no progress",
            ));
        }
        data = &data[written..];
        offset += written as u64;
    }
    Ok(())
}

fn hash_payload_with_buf(path: &Path, buffer: &mut [u8]) -> io::Result<OwnedDirectoryPayload> {
    let mut file = open_regular(path)?;
    let bytes = file.metadata()?.len();
    let payload = hash_file_with_buf(&file, bytes, buffer)?;
    if payload.bytes != bytes {
        return Err(invalid("owned payload changed while hashing"));
    }
    let _ = &mut file;
    Ok(payload)
}

fn read_xattrs(fd: i32, path: Option<&CString>) -> io::Result<Vec<(Vec<u8>, Vec<u8>)>> {
    let list = |buffer: *mut libc::c_char, size| {
        #[cfg(target_os = "linux")]
        unsafe {
            match path {
                Some(path) => libc::llistxattr(path.as_ptr(), buffer, size),
                None => libc::flistxattr(fd, buffer, size),
            }
        }
        #[cfg(target_os = "macos")]
        unsafe {
            match path {
                Some(path) => libc::listxattr(path.as_ptr(), buffer, size, libc::XATTR_NOFOLLOW),
                None => libc::flistxattr(fd, buffer, size, 0),
            }
        }
    };
    let count = list(std::ptr::null_mut(), 0);
    if count < 0 {
        let error = io::Error::last_os_error();
        if matches!(error.raw_os_error(), Some(libc::ENOTSUP)) {
            return Ok(Vec::new());
        }
        return Err(error);
    }
    if count == 0 {
        return Ok(Vec::new());
    }
    if count as usize > MAX_XATTR_BYTES {
        return Err(invalid("owned xattr list is too large"));
    }
    let mut names = vec![0; count as usize];
    if list(names.as_mut_ptr().cast(), names.len()) != count {
        return Err(invalid("owned xattrs changed while capturing"));
    }
    let mut output = Vec::new();
    for name in names
        .split(|byte| *byte == 0)
        .filter(|name| !name.is_empty())
    {
        // Host security labels and platform services do not belong to guest-owned metadata.
        // Refuse unknown namespaces rather than silently losing guest-requested attributes.
        #[cfg(target_os = "macos")]
        if matches!(
            name,
            b"com.apple.provenance" | b"com.apple.quarantine" | b"com.apple.macl"
        ) {
            continue;
        }
        if !portable_xattr(name) {
            return Err(io::Error::new(
                io::ErrorKind::Unsupported,
                format!(
                    "owned checkpoint cannot transport host security xattr {}",
                    String::from_utf8_lossy(name)
                ),
            ));
        }
        let c_name = CString::new(name).map_err(invalid)?;
        let get = |buffer: *mut libc::c_void, size| {
            #[cfg(target_os = "linux")]
            unsafe {
                match path {
                    Some(path) => libc::lgetxattr(path.as_ptr(), c_name.as_ptr(), buffer, size),
                    None => libc::fgetxattr(fd, c_name.as_ptr(), buffer, size),
                }
            }
            #[cfg(target_os = "macos")]
            unsafe {
                match path {
                    Some(path) => libc::getxattr(
                        path.as_ptr(),
                        c_name.as_ptr(),
                        buffer,
                        size,
                        0,
                        libc::XATTR_NOFOLLOW,
                    ),
                    None => libc::fgetxattr(fd, c_name.as_ptr(), buffer, size, 0, 0),
                }
            }
        };
        let size = get(std::ptr::null_mut(), 0);
        if size < 0 {
            return Err(io::Error::last_os_error());
        }
        if size as usize > MAX_XATTR_BYTES {
            return Err(invalid("owned xattr value is too large"));
        }
        let mut value = vec![0; size as usize];
        if get(value.as_mut_ptr().cast(), value.len()) != size {
            return Err(invalid("owned xattr changed while capturing"));
        }
        output.push((name.to_vec(), value));
    }
    output.sort_by(|left, right| left.0.cmp(&right.0));
    Ok(output)
}

fn portable_xattr(name: &[u8]) -> bool {
    #[cfg(target_os = "linux")]
    {
        name.starts_with(b"user.")
    }
    #[cfg(target_os = "macos")]
    {
        !matches!(
            name,
            b"com.apple.provenance" | b"com.apple.quarantine" | b"com.apple.macl"
        )
    }
}

fn open_regular(path: &Path) -> io::Result<File> {
    let file = open_nofollow(path, false)?;
    if !file.metadata()?.is_file() {
        return Err(invalid("owned payload is not a regular file"));
    }
    Ok(file)
}
