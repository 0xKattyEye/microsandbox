//! Immutable, self-contained generations of sandbox-owned directory storage.
//!
//! Callers must exclude every writer until capture finishes. Payloads are separate files so
//! filesystem device state stays bounded independently of the amount of application data.
//! Directory metadata is platform-family-specific: Unix generations cannot be restored on
//! Windows, or vice versa. This also applies when embedded in a disk-only snapshot archive.

use std::{
    collections::{BTreeMap, HashMap, HashSet, hash_map::RandomState},
    fs::{self, File},
    hash::{BuildHasher, Hasher},
    io::{self, Read, Write},
    path::{Path, PathBuf},
    sync::{Arc, Mutex},
};

use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

#[cfg(unix)]
#[path = "owned_unix.rs"]
mod platform;
#[cfg(windows)]
#[path = "owned_windows.rs"]
mod platform;

//--------------------------------------------------------------------------------------------------
// Constants
//--------------------------------------------------------------------------------------------------

const SCHEMA: &str = "microsandbox.owned-directory/1";
const DESCRIPTOR: &str = "directory.bin";
const MAX_DESCRIPTOR_BYTES: usize = 64 * 1024 * 1024;
const MAX_OBJECTS: usize = 1_000_000;
const MAX_PATH_DEPTH: usize = 256;

/// Per-operation reusable copy/hash scratch buffer size (fits in L2 cache without per-file
/// 1 MiB `mmap`/`munmap` churn).
const SCRATCH_BUFFER_BYTES: usize = 128 * 1024;

/// Threshold below which hashing a size-matched source file before staging avoids temp-file
/// writes and `fsync` on duplicate content on non-reflink filesystems.
const DEDUP_HASH_FIRST_MAX_BYTES: u64 = 128 * 1024;

//--------------------------------------------------------------------------------------------------
// Types
//--------------------------------------------------------------------------------------------------

/// A separately stored immutable file, addressed by lowercase SHA-256 of its complete bytes.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct OwnedDirectoryPayload {
    /// Lowercase, 64-character SHA-256 digest; payload path is `files/<digest>`.
    pub digest: String,
    /// Logical byte length, including sparse holes.
    pub bytes: u64,
}

/// Complete namespace and metadata for one immutable owned directory generation.
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct OwnedDirectorySnapshot {
    schema: String,
    platform: String,
    entries: Vec<NamespaceEntry>,
    objects: Vec<DirectoryObject>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
struct NamespaceEntry {
    components: Vec<Vec<u8>>,
    object: u64,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub(super) struct DirectoryObject {
    pub(super) kind: ObjectKind,
    metadata: platform::ObjectMetadata,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub(super) enum ObjectKind {
    Directory,
    File(OwnedDirectoryPayload),
    Symlink(Vec<u8>),
}

/// Capture/restore coordination shared by the runtime and its moved filesystem backend.
///
/// Only explicit checkpoints touch this mutex; ordinary filesystem operations do not.
#[derive(Clone, Debug, Default)]
pub struct OwnedDirectoryCheckpoint {
    inner: Arc<Mutex<CheckpointState>>,
}

#[derive(Debug, Default)]
struct CheckpointState {
    capture: Option<PathBuf>,
    completed: Option<OwnedDirectorySnapshot>,
    restore: Option<PathBuf>,
}

/// An unpublished generation. Its caller retains the quiescence boundary through `finish`.
pub(super) struct DirectoryCapture {
    source: PathBuf,
    destination: PathBuf,
    files_dir: PathBuf,
    snapshot: OwnedDirectorySnapshot,
    identities: HashMap<platform::FileIdentity, u64>,
    /// Reusable I/O + SHA-256 scratch buffer shared across every captured file.
    scratch: Vec<u8>,
    /// Digests already verified or published into `destination/files` during this single capture.
    verified_payloads: HashSet<String>,
    /// Logical byte lengths of payloads already sealed during this single capture.
    sealed_sizes: HashSet<u64>,
    /// Tracks whether the destination filesystem supports CoW file cloning.
    reflink_supported: bool,
    /// Per-capture monotonic staging file sequence seeded with process/capture entropy.
    staging_seq: u64,
    published: bool,
}

struct TempFileGuard {
    path: PathBuf,
    active: bool,
}

impl TempFileGuard {
    fn new(path: PathBuf) -> Self {
        Self { path, active: true }
    }

    fn disarm(&mut self) {
        self.active = false;
    }
}

impl Drop for TempFileGuard {
    fn drop(&mut self) {
        if self.active {
            let _ = fs::remove_file(&self.path);
        }
    }
}

//--------------------------------------------------------------------------------------------------
// Methods
//--------------------------------------------------------------------------------------------------

impl OwnedDirectoryCheckpoint {
    /// Arrange the next filesystem device capture to publish into a new private directory.
    pub fn prepare_capture(&self, generation_dir: &Path) -> io::Result<()> {
        let mut state = self.inner.lock().map_err(poisoned)?;
        if state.capture.is_some() {
            return Err(invalid("owned directory capture is already prepared"));
        }
        if generation_dir.try_exists()? {
            return Err(io::Error::new(
                io::ErrorKind::AlreadyExists,
                "owned generation exists",
            ));
        }
        state.completed = None;
        state.capture = Some(generation_dir.to_path_buf());
        Ok(())
    }

    /// Retrieve the generation sealed by a successful filesystem device capture.
    pub fn finish_capture(&self) -> io::Result<OwnedDirectorySnapshot> {
        self.inner
            .lock()
            .map_err(poisoned)?
            .completed
            .take()
            .ok_or_else(|| invalid("owned filesystem did not complete its prepared capture"))
    }

    /// Discard a prepared capture after a failed VM operation. Does not delete caller-owned paths.
    pub fn cancel_capture(&self) -> io::Result<()> {
        let mut state = self.inner.lock().map_err(poisoned)?;
        state.capture = None;
        state.completed = None;
        Ok(())
    }

    /// Set the verified generation used to reconstruct detached handles during full restore.
    ///
    /// The visible namespace must already have been privately materialized before constructing
    /// the destination backend. The owned device frame authenticates this descriptor's digest.
    pub fn set_restore(&self, generation_dir: &Path) -> io::Result<()> {
        self.inner.lock().map_err(poisoned)?.restore = Some(generation_dir.to_path_buf());
        Ok(())
    }

    pub(super) fn take_capture(&self) -> io::Result<PathBuf> {
        self.inner
            .lock()
            .map_err(poisoned)?
            .capture
            .take()
            .ok_or_else(|| invalid("owned filesystem capture has no prepared generation"))
    }

    pub(super) fn completed(&self, snapshot: OwnedDirectorySnapshot) -> io::Result<()> {
        self.inner.lock().map_err(poisoned)?.completed = Some(snapshot);
        Ok(())
    }

    pub(super) fn restore(&self) -> io::Result<PathBuf> {
        self.inner
            .lock()
            .map_err(poisoned)?
            .restore
            .clone()
            .ok_or_else(|| invalid("owned filesystem restore has no private generation"))
    }
}

impl OwnedDirectorySnapshot {
    /// Capture visible data while the caller holds the stopped/quiesced storage boundary.
    /// Detached process-owned objects are added by the live filesystem provider instead.
    pub fn capture(source: &Path, destination: &Path) -> io::Result<Self> {
        DirectoryCapture::new(source, destination)?.finish()
    }

    /// Read the bounded descriptor and verify every separately stored file payload.
    pub fn open(generation_dir: &Path) -> io::Result<Self> {
        platform::open_nofollow(generation_dir, true)?;
        platform::open_nofollow(&generation_dir.join("files"), true)?;
        let descriptor = open_regular(&generation_dir.join(DESCRIPTOR))?;
        let mut bytes = Vec::new();
        descriptor
            .take(MAX_DESCRIPTOR_BYTES as u64 + 1)
            .read_to_end(&mut bytes)?;
        let snapshot = Self::from_descriptor_bytes(&bytes)?;
        let mut scratch = vec![0u8; SCRATCH_BUFFER_BYTES];
        let mut seen_digests = HashSet::with_capacity(snapshot.objects.len());
        for object in &snapshot.objects {
            if let ObjectKind::File(payload) = &object.kind
                && seen_digests.insert(payload.digest.as_str())
            {
                platform::verify_payload_with_buf(
                    &generation_dir.join("files").join(&payload.digest),
                    payload,
                    &mut scratch,
                )?;
            }
        }
        Ok(snapshot)
    }

    /// Open a generation whose descriptor digest came from the enclosing verified artifact.
    pub fn open_expected(generation_dir: &Path, digest: &str) -> io::Result<Self> {
        let snapshot = Self::open(generation_dir)?;
        if snapshot.digest()? != digest {
            return Err(invalid("owned directory descriptor digest differs"));
        }
        Ok(snapshot)
    }

    /// Decode and structurally validate a descriptor, without opening its payload paths.
    pub fn from_descriptor_bytes(bytes: &[u8]) -> io::Result<Self> {
        if bytes.len() > MAX_DESCRIPTOR_BYTES {
            return Err(invalid("owned directory descriptor exceeds 64 MiB"));
        }
        let (snapshot, consumed): (Self, usize) = bincode::serde::decode_from_slice(
            bytes,
            bincode::config::standard()
                .with_little_endian()
                .with_fixed_int_encoding()
                .with_limit::<MAX_DESCRIPTOR_BYTES>(),
        )
        .map_err(invalid)?;
        if consumed != bytes.len() {
            return Err(invalid("owned directory descriptor has trailing bytes"));
        }
        snapshot.validate()?;
        Ok(snapshot)
    }

    /// Return the deterministic bytes stored as `directory.bin`.
    pub fn descriptor_bytes(&self) -> io::Result<Vec<u8>> {
        self.validate()?;
        let bytes = bincode::serde::encode_to_vec(
            self,
            bincode::config::standard()
                .with_little_endian()
                .with_fixed_int_encoding()
                .with_limit::<MAX_DESCRIPTOR_BYTES>(),
        )
        .map_err(invalid)?;
        if bytes.len() > MAX_DESCRIPTOR_BYTES {
            return Err(invalid("owned directory descriptor exceeds 64 MiB"));
        }
        Ok(bytes)
    }

    /// Lowercase SHA-256 over the exact `directory.bin` bytes.
    pub fn digest(&self) -> io::Result<String> {
        Ok(hex::encode(Sha256::digest(self.descriptor_bytes()?)))
    }

    /// Sorted, deduplicated file payload inventory, including detached execution objects.
    pub fn payloads(&self) -> Vec<OwnedDirectoryPayload> {
        let unique: BTreeMap<&str, &OwnedDirectoryPayload> = self
            .objects
            .iter()
            .filter_map(|object| match &object.kind {
                ObjectKind::File(payload) => Some((payload.digest.as_str(), payload)),
                _ => None,
            })
            .collect();
        unique.into_values().cloned().collect()
    }

    /// Create an independent visible namespace at a previously absent destination.
    ///
    /// Detached objects are intentionally omitted for cold boot. Full restore reconstructs
    /// them through the backend state. No writable inode is hardlinked to sealed payloads.
    pub fn materialize(&self, generation_dir: &Path, child_root: &Path) -> io::Result<()> {
        self.validate()?;
        platform::open_nofollow(generation_dir, true)?;
        platform::open_nofollow(&generation_dir.join("files"), true)?;
        let parent = child_root
            .parent()
            .ok_or_else(|| invalid("owned root has no parent"))?;
        let stage = tempfile::Builder::new()
            .prefix(".owned-directory-")
            .tempdir_in(parent)?;
        let root = stage.path().join("data");
        fs::create_dir(&root)?;

        let parents = self.validate_with_parents()?;
        let mut scratch = vec![0u8; SCRATCH_BUFFER_BYTES];
        let mut reflink_supported = true;
        let mut materialized_paths: Vec<PathBuf> = Vec::with_capacity(self.entries.len());
        let files_dir = generation_dir.join("files");
        let mut object_first_entry: Vec<Option<usize>> = vec![None; self.objects.len()];

        for (entry_idx, entry) in self.entries.iter().enumerate() {
            let path = if entry.components.is_empty() {
                object_first_entry[entry.object as usize] = Some(entry_idx);
                materialized_paths.push(root.clone());
                continue;
            } else {
                let parent_path = &materialized_paths[parents[entry_idx]];
                let leaf = &entry.components[entry.components.len() - 1];
                join_leaf(parent_path, leaf)?
            };

            if let Some(existing_idx) = object_first_entry[entry.object as usize] {
                // Only internal aliases share an inode; payload files themselves never do.
                platform::hardlink(&materialized_paths[existing_idx], &path)?;
            } else {
                self.materialize_object_at(
                    &files_dir,
                    entry.object,
                    &path,
                    &root,
                    &mut scratch,
                    &mut reflink_supported,
                )?;
                object_first_entry[entry.object as usize] = Some(entry_idx);
            }
            materialized_paths.push(path);
        }

        // Metadata is applied after children so restrictive directory modes do not obstruct
        // construction and restored modification times are not overwritten by insertion.
        for (entry_idx, entry) in self.entries.iter().enumerate().rev() {
            platform::apply_metadata(
                &root,
                &materialized_paths[entry_idx],
                &self.objects[entry.object as usize].metadata,
            )?;
        }

        if child_root.try_exists()? {
            return Err(io::Error::new(
                io::ErrorKind::AlreadyExists,
                "owned destination exists",
            ));
        }
        fs::rename(&root, child_root)?;
        sync_directory(parent)?;
        Ok(())
    }

    pub(super) fn object(&self, id: u64) -> io::Result<&DirectoryObject> {
        self.objects
            .get(usize::try_from(id).map_err(invalid)?)
            .ok_or_else(|| invalid("owned directory references an absent object"))
    }

    /// A retained inode can still have an unobserved hardlink in the captured namespace.
    /// Reuse that child inode rather than cloning a detached copy and breaking the alias.
    pub(super) fn visible_object_path(&self, root: &Path, id: u64) -> io::Result<Option<PathBuf>> {
        self.entries
            .iter()
            .find(|entry| entry.object == id)
            .map(|entry| join_components(root, &entry.components))
            .transpose()
    }

    pub(super) fn materialize_object(
        &self,
        generation_dir: &Path,
        id: u64,
        destination: &Path,
    ) -> io::Result<()> {
        let root = destination
            .parent()
            .ok_or_else(|| invalid("owned object has no parent"))?;
        let mut scratch = vec![0u8; SCRATCH_BUFFER_BYTES];
        let mut reflink_supported = true;
        let files_dir = generation_dir.join("files");
        self.materialize_object_at(
            &files_dir,
            id,
            destination,
            root,
            &mut scratch,
            &mut reflink_supported,
        )
    }

    fn materialize_object_at(
        &self,
        files_dir: &Path,
        id: u64,
        destination: &Path,
        metadata_root: &Path,
        scratch: &mut [u8],
        reflink_supported: &mut bool,
    ) -> io::Result<()> {
        let object = self.object(id)?;
        match &object.kind {
            ObjectKind::Directory => fs::create_dir(destination)?,
            ObjectKind::Symlink(target) => platform::symlink(target, destination)?,
            ObjectKind::File(payload) => {
                let source = files_dir.join(&payload.digest);
                platform::copy_and_verify(
                    &source,
                    destination,
                    payload,
                    scratch,
                    reflink_supported,
                )?;
            }
        }
        platform::apply_metadata(metadata_root, destination, &object.metadata)?;
        Ok(())
    }

    fn validate(&self) -> io::Result<()> {
        let _ = self.validate_with_parents()?;
        Ok(())
    }

    fn validate_with_parents(&self) -> io::Result<Vec<usize>> {
        if self.schema != SCHEMA
            || self.platform != capture_platform()
            || self.entries.is_empty()
            || self.objects.len() > MAX_OBJECTS
            || self.entries.len() > MAX_OBJECTS
        {
            return Err(invalid("invalid owned directory schema or inventory size"));
        }
        // Entries are validated in parent-before-child order. Keying a flat arena by
        // `(parent_node, component_slice)` validates arbitrary path depth without cloning
        // component `Vec`s, while a DFS prefix chain resolves consecutive descendants in O(1)
        // hash lookups.
        let entry_count = self.entries.len();
        let mut parents: Vec<usize> = Vec::with_capacity(entry_count);
        let mut arena_children: HashMap<(usize, &[u8]), usize> =
            HashMap::with_capacity(entry_count);
        let mut arena_component: Vec<&[u8]> = Vec::with_capacity(entry_count);
        let mut arena_is_dir: Vec<bool> = Vec::with_capacity(entry_count);
        let mut seen_objects = HashSet::with_capacity(self.objects.len());
        let mut last_chain: Vec<usize> = Vec::with_capacity(16);
        let mut fallback_chain: Vec<usize> = Vec::with_capacity(16);

        for (index, entry) in self.entries.iter().enumerate() {
            validate_components(&entry.components)?;
            let object = self.object(entry.object)?;
            let is_dir = matches!(object.kind, ObjectKind::Directory);
            if index == 0 {
                if !entry.components.is_empty() || !is_dir {
                    return Err(invalid(
                        "owned namespace must start with its directory root",
                    ));
                }
                parents.push(0);
                arena_component.push(&[]);
                arena_is_dir.push(true);
                seen_objects.insert(entry.object);
                continue;
            }
            let Some((leaf, parent_components)) = entry.components.split_last() else {
                return Err(invalid(
                    "owned namespace parent is missing or not a directory",
                ));
            };
            let parent_depth = parent_components.len();
            let parent_node = if parent_depth == 0 {
                0
            } else if parent_depth <= last_chain.len()
                && (0..parent_depth)
                    .all(|k| arena_component[last_chain[k]] == parent_components[k].as_slice())
            {
                last_chain[parent_depth - 1]
            } else {
                fallback_chain.clear();
                let mut cur = 0;
                for part in parent_components {
                    let Some(&next) = arena_children.get(&(cur, part.as_slice())) else {
                        return Err(invalid(
                            "owned namespace parent is missing or not a directory",
                        ));
                    };
                    fallback_chain.push(next);
                    cur = next;
                }
                std::mem::swap(&mut last_chain, &mut fallback_chain);
                cur
            };
            if !arena_is_dir[parent_node] {
                return Err(invalid(
                    "owned namespace parent is missing or not a directory",
                ));
            }
            if arena_children
                .insert((parent_node, leaf.as_slice()), index)
                .is_some()
            {
                return Err(invalid(
                    "duplicate owned path or unsupported directory alias",
                ));
            }
            parents.push(parent_node);
            arena_component.push(leaf.as_slice());
            arena_is_dir.push(is_dir);
            last_chain.truncate(parent_depth);
            last_chain.push(index);
            if !seen_objects.insert(entry.object) && is_dir {
                return Err(invalid(
                    "duplicate owned path or unsupported directory alias",
                ));
            }
        }
        let mut payload_sizes = BTreeMap::new();
        for object in &self.objects {
            platform::validate_metadata(&object.metadata)?;
            if let ObjectKind::File(payload) = &object.kind
                && (!valid_digest(&payload.digest)
                    || payload_sizes
                        .insert(&payload.digest, payload.bytes)
                        .is_some_and(|size| size != payload.bytes))
            {
                return Err(invalid("invalid or inconsistent owned payload identity"));
            }
            if let ObjectKind::Symlink(target) = &object.kind
                && (target.is_empty() || target.contains(&0) || target.len() > 65536)
            {
                return Err(invalid("invalid owned symlink target"));
            }
        }
        Ok(parents)
    }
}

impl DirectoryCapture {
    pub(super) fn new(source: &Path, destination: &Path) -> io::Result<Self> {
        if !fs::symlink_metadata(source)?.is_dir() {
            return Err(invalid("owned source must be a real directory"));
        }
        let parent = destination
            .parent()
            .ok_or_else(|| invalid("owned generation has no parent"))?;
        if parent.canonicalize()?.starts_with(source.canonicalize()?) {
            return Err(invalid(
                "owned generation cannot be written inside its source namespace",
            ));
        }
        microsandbox_utils::private_file::create_private_directory(destination)?;
        let files_dir = destination.join("files");
        microsandbox_utils::private_file::create_private_directory(&files_dir)?;
        let staging_seed = RandomState::new().build_hasher().finish();
        let mut capture = Self {
            source: source.into(),
            destination: destination.into(),
            files_dir,
            snapshot: OwnedDirectorySnapshot {
                schema: SCHEMA.into(),
                platform: capture_platform().into(),
                entries: Vec::new(),
                objects: Vec::new(),
            },
            identities: HashMap::new(),
            scratch: vec![0u8; SCRATCH_BUFFER_BYTES],
            verified_payloads: HashSet::new(),
            sealed_sizes: HashSet::new(),
            reflink_supported: true,
            staging_seq: staging_seed,
            published: false,
        };
        let mut path_buf = source.to_path_buf();
        let mut components = Vec::with_capacity(16);
        capture.walk(&mut path_buf, &mut components, None)?;
        Ok(capture)
    }

    pub(super) fn add_detached(&mut self, file: &File) -> io::Result<u64> {
        let pinned = file.metadata()?;
        if !pinned.is_file() {
            return Err(io::Error::new(
                io::ErrorKind::Unsupported,
                "owned checkpoint supports detached regular files only",
            ));
        }
        let id = platform::file_identity(file, &pinned)?;
        if let Some(id) = self.identities.get(&id) {
            return Ok(*id);
        }
        let metadata = platform::file_metadata(file, &pinned, &self.source, None)?;
        let object = DirectoryObject {
            kind: ObjectKind::File(self.seal_file(file, &pinned)?),
            metadata,
        };
        self.insert_object(id, object)
    }

    pub(super) fn finish(mut self) -> io::Result<OwnedDirectorySnapshot> {
        let bytes = self.snapshot.descriptor_bytes()?;
        // This descriptor is host-managed checkpoint metadata. Guest modes live in its
        // serialized objects and are restored separately; they do not govern this file.
        let mut file =
            microsandbox_utils::private_file::create_new(&self.destination.join(DESCRIPTOR))?;
        file.write_all(&bytes)?;
        file.sync_all()?;
        sync_directory(&self.destination.join("files"))?;
        sync_directory(&self.destination)?;
        self.published = true;
        Ok(std::mem::replace(
            &mut self.snapshot,
            OwnedDirectorySnapshot {
                schema: SCHEMA.into(),
                platform: capture_platform().into(),
                entries: Vec::new(),
                objects: Vec::new(),
            },
        ))
    }

    /// Store guest metadata known only to the live backend, particularly for detached files.
    pub(super) fn set_guest_metadata(
        &mut self,
        object: u64,
        uid: u32,
        gid: u32,
        mode: u32,
        rdev: u32,
    ) -> io::Result<()> {
        let object = self
            .snapshot
            .objects
            .get_mut(usize::try_from(object).map_err(invalid)?)
            .ok_or_else(|| invalid("owned metadata references an absent object"))?;
        platform::set_guest_metadata(&mut object.metadata, uid, gid, mode, rdev)
    }

    fn walk(
        &mut self,
        path: &mut PathBuf,
        components: &mut Vec<Vec<u8>>,
        known_type: Option<fs::FileType>,
    ) -> io::Result<()> {
        validate_components(components)?;
        if self.snapshot.entries.len() >= MAX_OBJECTS {
            return Err(invalid("owned directory has too many entries"));
        }
        let lstat_meta = match known_type {
            Some(ft) if ft.is_symlink() => Some(fs::symlink_metadata(&*path)?),
            Some(_) => None,
            None => Some(fs::symlink_metadata(&*path)?),
        };
        let (identity, object, pinned_dir_file) =
            if lstat_meta.as_ref().is_some_and(fs::Metadata::is_symlink) {
                let metadata = lstat_meta.unwrap();
                let identity = platform::symlink_identity(&metadata)?;
                if let Some(object) = self.identities.get(&identity).copied() {
                    self.snapshot.entries.push(NamespaceEntry {
                        components: components.clone(),
                        object,
                    });
                    return Ok(());
                }
                (
                    Some(identity),
                    DirectoryObject {
                        kind: ObjectKind::Symlink(platform::path_bytes(&fs::read_link(&*path)?)?),
                        metadata: platform::path_metadata(&self.source, path, true)?,
                    },
                    None,
                )
            } else {
                let file = match known_type {
                    Some(ft) if ft.is_dir() => platform::open_nofollow_dir(path)?,
                    Some(ft) if ft.is_file() => platform::open_nofollow_regular(path)?,
                    Some(_) => {
                        return Err(io::Error::new(
                            io::ErrorKind::Unsupported,
                            "owned directory contains a special host object",
                        ));
                    }
                    None => {
                        let metadata = lstat_meta.unwrap();
                        if !metadata.is_dir() && !metadata.is_file() {
                            return Err(io::Error::new(
                                io::ErrorKind::Unsupported,
                                "owned directory contains a special host object",
                            ));
                        }
                        platform::open_nofollow(path, metadata.is_dir())?
                    }
                };
                let pinned = file.metadata()?;
                if !pinned.is_dir() && !pinned.is_file() {
                    return Err(io::Error::new(
                        io::ErrorKind::Unsupported,
                        "owned directory contains a special host object",
                    ));
                }
                let identity = platform::file_identity(&file, &pinned)?;
                // Read metadata before copying bytes: our reads can update access time.
                let obj_metadata =
                    platform::file_metadata(&file, &pinned, &self.source, Some(path))?;
                if let Some(object) = self.identities.get(&identity).copied() {
                    platform::validate_alias_metadata(
                        &self.snapshot.object(object)?.metadata,
                        &obj_metadata,
                    )?;
                    self.snapshot.entries.push(NamespaceEntry {
                        components: components.clone(),
                        object,
                    });
                    return Ok(());
                }
                let is_dir = pinned.is_dir();
                let kind = if is_dir {
                    ObjectKind::Directory
                } else {
                    ObjectKind::File(self.seal_file(&file, &pinned)?)
                };
                (
                    Some(identity),
                    DirectoryObject {
                        kind,
                        metadata: obj_metadata,
                    },
                    is_dir.then_some(file),
                )
            };
        let object = match identity {
            Some(identity) => self.insert_object(identity, object)?,
            None => {
                let id = self.snapshot.objects.len() as u64;
                self.snapshot.objects.push(object);
                id
            }
        };
        self.snapshot.entries.push(NamespaceEntry {
            components: components.clone(),
            object,
        });
        if let Some(dir_file) = pinned_dir_file {
            let mut children: Vec<(std::ffi::OsString, Option<fs::FileType>)> =
                fs::read_dir(&*path)?
                    .map(|entry| {
                        let entry = entry?;
                        let ft = entry.file_type().ok();
                        Ok((entry.file_name(), ft))
                    })
                    .collect::<io::Result<Vec<_>>>()?;
            children.sort_by(|left, right| left.0.cmp(&right.0));
            for (name, ft) in children {
                if platform::skip_entry(&name) {
                    continue;
                }
                components.push(platform::path_bytes(Path::new(&name))?);
                path.push(&name);
                let result = self.walk(path, components, ft);
                path.pop();
                components.pop();
                result?;
            }
            drop(dir_file);
        }
        Ok(())
    }

    fn insert_object(
        &mut self,
        identity: platform::FileIdentity,
        object: DirectoryObject,
    ) -> io::Result<u64> {
        if self.snapshot.objects.len() >= MAX_OBJECTS {
            return Err(invalid("too many owned objects"));
        }
        let id = self.snapshot.objects.len() as u64;
        self.identities.insert(identity, id);
        self.snapshot.objects.push(object);
        Ok(id)
    }

    fn seal_file(
        &mut self,
        file: &File,
        pinned: &fs::Metadata,
    ) -> io::Result<OwnedDirectoryPayload> {
        let before = platform::stamp_from_metadata(pinned);

        // When another payload of this exact byte size was already sealed in this capture,
        // pre-hashing from hot page cache avoids staging + fsyncing duplicate content on both
        // reflink filesystems and small files on non-reflink filesystems. Unique-size files go
        // straight into single-pass copy + SHA-256 without a redundant read pass.
        let maybe_dup = self.sealed_sizes.contains(&before.2)
            && (self.reflink_supported || before.2 <= DEDUP_HASH_FIRST_MAX_BYTES);

        if maybe_dup {
            let payload = platform::hash_file_with_buf(file, before.2, &mut self.scratch)?;
            if before != platform::stamp(file)? {
                return Err(invalid("owned file changed during quiesced capture"));
            }
            if self.verified_payloads.contains(&payload.digest) {
                return Ok(payload);
            }
            // `DirectoryCapture` exclusively created `files/`, so an absent entry in
            // `verified_payloads` guarantees the destination path does not yet exist.
            let (tmp_path, mut guard) = self.next_staging_file();
            let (copied, _) = platform::copy_detached_and_hash(
                file,
                before.2,
                &tmp_path,
                &mut self.scratch,
                &mut self.reflink_supported,
            )?;
            if before != platform::stamp(file)? {
                return Err(invalid("owned file changed during quiesced capture"));
            }
            if copied != payload || copied.bytes != before.2 {
                return Err(invalid("owned file changed during capture"));
            }
            let destination = self.files_dir.join(&payload.digest);
            fs::rename(&tmp_path, destination)?;
            guard.disarm();
            self.verified_payloads.insert(payload.digest.clone());
            return Ok(payload);
        }

        // Single-pass copy + SHA-256 hash directly into a staging file in `files/`.
        let (tmp_path, mut guard) = self.next_staging_file();
        let (payload, _) = platform::copy_detached_and_hash(
            file,
            before.2,
            &tmp_path,
            &mut self.scratch,
            &mut self.reflink_supported,
        )?;
        if before != platform::stamp(file)? || payload.bytes != before.2 {
            return Err(invalid("owned file changed during quiesced capture"));
        }
        if !self.verified_payloads.contains(&payload.digest) {
            let destination = self.files_dir.join(&payload.digest);
            fs::rename(&tmp_path, destination)?;
            guard.disarm();
            self.verified_payloads.insert(payload.digest.clone());
        }
        self.sealed_sizes.insert(payload.bytes);
        Ok(payload)
    }

    fn next_staging_file(&mut self) -> (PathBuf, TempFileGuard) {
        self.staging_seq = self.staging_seq.wrapping_add(1);
        let mut path = self.files_dir.clone();
        path.push(format!(".file-{:016x}.tmp", self.staging_seq));
        let guard = TempFileGuard::new(path.clone());
        (path, guard)
    }
}

//--------------------------------------------------------------------------------------------------
// Trait Implementations
//--------------------------------------------------------------------------------------------------

impl Drop for DirectoryCapture {
    fn drop(&mut self) {
        if !self.published {
            // This capture exclusively created the directory. Never apply cleanup to the
            // source namespace or to a pre-existing generation supplied by another caller.
            if let Err(error) = fs::remove_dir_all(&self.destination) {
                tracing::warn!(path = %self.destination.display(), %error, "failed to remove incomplete owned directory generation");
            }
        }
    }
}

//--------------------------------------------------------------------------------------------------
// Functions
//--------------------------------------------------------------------------------------------------

fn capture_platform() -> &'static str {
    if cfg!(windows) { "windows" } else { "unix" }
}

fn open_regular(path: &Path) -> io::Result<File> {
    let file = platform::open_nofollow(path, false)?;
    if !file.metadata()?.is_file() {
        return Err(invalid("owned payload is not a regular file"));
    }
    Ok(file)
}

fn valid_digest(digest: &str) -> bool {
    digest.len() == 64
        && digest
            .bytes()
            .all(|byte| byte.is_ascii_digit() || (b'a'..=b'f').contains(&byte))
}

fn validate_components(components: &[Vec<u8>]) -> io::Result<()> {
    if components.len() > MAX_PATH_DEPTH
        || components.iter().any(|part| {
            part.is_empty()
                || part.len() > 255
                || part == b"."
                || part == b".."
                || part.contains(&0)
                || part.contains(&b'/')
        })
    {
        return Err(invalid("invalid owned namespace path"));
    }
    // Reject platform aliases (notably Win32 device names and ADS separators) while
    // admitting the descriptor, before creating any destination namespace entries.
    for component in components {
        platform::validate_component(component)?;
    }
    Ok(())
}

fn join_leaf(parent: &Path, leaf: &[u8]) -> io::Result<PathBuf> {
    let mut path = parent.to_path_buf();
    path.push(platform::component(leaf)?);
    Ok(path)
}

fn join_components(root: &Path, components: &[Vec<u8>]) -> io::Result<PathBuf> {
    validate_components(components)?;
    let mut path = root.to_path_buf();
    for component in components {
        path.push(platform::component(component)?);
    }
    Ok(path)
}

fn sync_directory(path: &Path) -> io::Result<()> {
    #[cfg(unix)]
    File::open(path)?.sync_all()?;
    #[cfg(not(unix))]
    let _ = path;
    Ok(())
}

fn invalid(error: impl std::fmt::Display) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, error.to_string())
}
fn poisoned<T>(error: std::sync::PoisonError<T>) -> io::Error {
    invalid(error)
}

//--------------------------------------------------------------------------------------------------
// Tests
//--------------------------------------------------------------------------------------------------

#[cfg(all(test, unix))]
mod tests {
    use std::fs::OpenOptions;
    use std::os::unix::fs::{FileExt, MetadataExt, PermissionsExt};

    use super::*;

    #[test]
    fn namespace_roundtrip_preserves_hardlinks_symlinks_sparse_data_and_privacy() {
        let temporary = tempfile::tempdir().unwrap();
        let source = temporary.path().join("source");
        fs::create_dir(&source).unwrap();
        fs::create_dir(source.join("nested")).unwrap();
        let file = File::create(source.join("nested/data")).unwrap();
        file.set_len(8 * 1024 * 1024).unwrap();
        file.write_all_at(b"tail", 8 * 1024 * 1024 - 4).unwrap();
        file.sync_all().unwrap();
        fs::set_permissions(
            source.join("nested/data"),
            fs::Permissions::from_mode(0o751),
        )
        .unwrap();
        #[cfg(target_os = "macos")]
        assert!(
            std::process::Command::new("/bin/chmod")
                .args(["+a", "everyone allow read"])
                .arg(source.join("nested/data"))
                .status()
                .unwrap()
                .success()
        );
        let source_blocks = file.metadata().unwrap().blocks();
        fs::hard_link(source.join("nested/data"), source.join("alias")).unwrap();
        std::os::unix::fs::symlink("/never-follow-this", source.join("link")).unwrap();
        let generation = temporary.path().join("generation");
        let captured = OwnedDirectorySnapshot::capture(&source, &generation).unwrap();
        let expected = captured.digest().unwrap();
        for payload in fs::read_dir(generation.join("files")).unwrap() {
            let file = File::open(payload.unwrap().path()).unwrap();
            microsandbox_utils::private_file::verify(&file).unwrap();
        }
        assert_eq!(
            fs::metadata(source.join("nested/data")).unwrap().mode() & 0o777,
            0o751
        );
        for path in [&generation, &generation.join("files")] {
            assert_eq!(fs::metadata(path).unwrap().mode() & 0o777, 0o700);
        }
        assert_eq!(
            fs::metadata(generation.join(DESCRIPTOR)).unwrap().mode() & 0o777,
            0o600
        );
        fs::remove_dir_all(&source).unwrap();
        let snapshot = OwnedDirectorySnapshot::open_expected(&generation, &expected).unwrap();
        let child = temporary.path().join("child");
        let sibling = temporary.path().join("sibling");
        snapshot.materialize(&generation, &child).unwrap();
        snapshot.materialize(&generation, &sibling).unwrap();
        assert_eq!(
            fs::metadata(child.join("nested/data")).unwrap().mode() & 0o777,
            0o751
        );
        assert_eq!(
            fs::metadata(child.join("alias")).unwrap().ino(),
            fs::metadata(child.join("nested/data")).unwrap().ino()
        );
        assert_ne!(
            fs::metadata(child.join("alias")).unwrap().ino(),
            fs::metadata(sibling.join("alias")).unwrap().ino()
        );
        assert_eq!(
            fs::read_link(child.join("link")).unwrap(),
            Path::new("/never-follow-this")
        );
        // Some APFS temporary volumes allocate ftruncate-created ranges eagerly. Preserve
        // sparse allocation where the source supports it; never require unavailable holes.
        assert!(fs::metadata(child.join("alias")).unwrap().blocks() <= source_blocks + 16);
        OpenOptions::new()
            .write(true)
            .open(child.join("alias"))
            .unwrap()
            .write_all_at(b"child", 0)
            .unwrap();
        let mut bytes = [1; 5];
        File::open(sibling.join("alias"))
            .unwrap()
            .read_exact_at(&mut bytes, 0)
            .unwrap();
        assert_eq!(bytes, [0; 5]);
        OwnedDirectorySnapshot::open_expected(&generation, &expected).unwrap();
    }

    #[test]
    fn malformed_namespace_and_changed_payload_are_rejected() {
        let temp = tempfile::tempdir().unwrap();
        let source = temp.path().join("source");
        fs::create_dir(&source).unwrap();
        fs::write(source.join("file"), b"data").unwrap();
        let generation = temp.path().join("generation");
        let mut snapshot = OwnedDirectorySnapshot::capture(&source, &generation).unwrap();
        snapshot.entries[1].components = vec![b"..".to_vec(), b"escape".to_vec()];
        assert!(snapshot.descriptor_bytes().is_err());
        let payload = snapshot.payloads().remove(0);
        fs::write(generation.join("files").join(payload.digest), b"changed").unwrap();
        assert!(OwnedDirectorySnapshot::open(&generation).is_err());
    }

    #[test]
    fn native_symlink_hardlinks_preserve_identity_without_following_target() {
        let temporary = tempfile::tempdir().unwrap();
        let source = temporary.path().join("source");
        fs::create_dir(&source).unwrap();
        std::os::unix::fs::symlink("/absent-owned-test-target", source.join("link")).unwrap();
        platform::hardlink(&source.join("link"), &source.join("alias")).unwrap();
        let original = fs::symlink_metadata(source.join("link")).unwrap();
        assert_eq!(
            original.ino(),
            fs::symlink_metadata(source.join("alias")).unwrap().ino()
        );
        assert_eq!(original.nlink(), 2);
        let generation = temporary.path().join("generation");
        let snapshot = OwnedDirectorySnapshot::capture(&source, &generation).unwrap();
        assert_eq!(
            snapshot.objects.len(),
            2,
            "root and one shared symlink object"
        );
        fs::remove_dir_all(&source).unwrap();
        let snapshot = OwnedDirectorySnapshot::open(&generation).unwrap();
        let child = temporary.path().join("child");
        snapshot.materialize(&generation, &child).unwrap();
        let link = fs::symlink_metadata(child.join("link")).unwrap();
        assert!(link.is_symlink());
        assert_eq!(
            link.ino(),
            fs::symlink_metadata(child.join("alias")).unwrap().ino()
        );
        assert_eq!(link.nlink(), 2);
        fs::remove_file(child.join("link")).unwrap();
        assert_eq!(
            fs::symlink_metadata(child.join("alias")).unwrap().nlink(),
            1
        );
        assert_eq!(
            fs::read_link(child.join("alias")).unwrap(),
            Path::new("/absent-owned-test-target")
        );
    }

    #[test]
    fn identical_payloads_keep_distinct_guest_metadata() {
        use crate::backends::shared::stat_override;
        use std::os::fd::AsRawFd;

        let temp = tempfile::tempdir().unwrap();
        let source = temp.path().join("source");
        fs::create_dir(&source).unwrap();
        for name in ["a", "b"] {
            fs::write(source.join(name), b"identical bytes").unwrap();
        }
        let a = File::open(source.join("a")).unwrap();
        stat_override::set_override(a.as_raw_fd(), 1234, 4321, 0o100640, 0).unwrap();
        let generation = temp.path().join("generation");
        let snapshot = OwnedDirectorySnapshot::capture(&source, &generation).unwrap();
        assert_eq!(snapshot.payloads().len(), 1);
        let child = temp.path().join("child");
        snapshot.materialize(&generation, &child).unwrap();
        let a = File::open(child.join("a")).unwrap();
        let a_metadata = stat_override::get_override(a.as_raw_fd(), true, true)
            .unwrap()
            .unwrap();
        let owner = (a_metadata.uid, a_metadata.gid, a_metadata.mode);
        assert_eq!(owner, (1234, 4321, 0o100640));
        let b = File::open(child.join("b")).unwrap();
        assert!(
            stat_override::get_override(b.as_raw_fd(), true, true)
                .unwrap()
                .is_none()
        );
        assert_ne!(a.metadata().unwrap().ino(), b.metadata().unwrap().ino());
    }

    #[test]
    fn sparse_coalescing_handles_unaligned_empty_and_large_dedup_files() {
        let temp = tempfile::tempdir().unwrap();
        let source = temp.path().join("source");
        fs::create_dir_all(source.join("deep/a/b/c/d")).unwrap();

        let cases: [(&str, Vec<u8>); 7] = [
            ("empty.bin", Vec::new()),
            ("tiny.bin", vec![0xAB; 13]),
            ("unaligned_zero.bin", vec![0u8; 4097]),
            ("boundary.bin", {
                let mut data = vec![0u8; 128 * 1024 + 777];
                data[4095] = 0x11;
                data[4096] = 0x22;
                data[128 * 1024 - 1] = 0x33;
                data[128 * 1024] = 0x44;
                data[128 * 1024 + 776] = 0x55;
                data
            }),
            ("sparse_multi.bin", {
                let mut data = vec![0u8; 256 * 1024];
                data[0..64].fill(0x7A);
                data[128 * 1024 - 32..128 * 1024 + 32].fill(0x7B);
                data[256 * 1024 - 64..256 * 1024].fill(0x7C);
                data
            }),
            ("all_zero_large.bin", vec![0u8; 256 * 1024]),
            ("deep/a/b/c/d/leaf.bin", vec![0x5C; 200_000]),
        ];

        for (rel, data) in &cases {
            fs::write(source.join(rel), data).unwrap();
        }
        // Duplicate of a >128 KiB file exercises the non-maybe_dup staging dedup path too.
        fs::write(source.join("leaf_dup.bin"), vec![0x5C; 200_000]).unwrap();

        let generation = temp.path().join("generation");
        let snap = OwnedDirectorySnapshot::capture(&source, &generation).unwrap();
        // 200_000-byte leaf and leaf_dup share one sealed payload.
        assert_eq!(snap.payloads().len(), cases.len());

        fs::remove_dir_all(&source).unwrap();
        let reopened = OwnedDirectorySnapshot::open(&generation).unwrap();
        let child = temp.path().join("child");
        reopened.materialize(&generation, &child).unwrap();

        for (rel, expected) in &cases {
            assert_eq!(fs::read(child.join(rel)).unwrap(), *expected, "case {rel}");
        }
        assert_eq!(
            fs::read(child.join("leaf_dup.bin")).unwrap(),
            vec![0x5C; 200_000]
        );

        // Mutating one materialized copy must not affect its sibling copy.
        OpenOptions::new()
            .write(true)
            .open(child.join("leaf_dup.bin"))
            .unwrap()
            .write_all_at(b"Z", 0)
            .unwrap();
        assert_eq!(
            fs::read(child.join("deep/a/b/c/d/leaf.bin")).unwrap()[0],
            0x5C
        );
    }

    #[test]
    fn descriptor_validation_checks_parent_before_child_and_rejects_invalid_trees() {
        let temp = tempfile::tempdir().unwrap();
        let source = temp.path().join("source");
        fs::create_dir_all(source.join("a/b/c")).unwrap();
        fs::write(source.join("a/b/c/one"), b"1").unwrap();
        fs::write(source.join("a/two"), b"2").unwrap();
        let generation = temp.path().join("generation");
        let valid = OwnedDirectorySnapshot::capture(&source, &generation).unwrap();

        // Reordering sibling branches (still parent-before-child: a/b after a/two) must validate cleanly.
        let mut reordered = valid.clone();
        let b_pos = reordered
            .entries
            .iter()
            .position(|e| e.components == vec![b"a".to_vec(), b"b".to_vec()])
            .unwrap();
        let two_entry = reordered.entries.remove(
            reordered
                .entries
                .iter()
                .position(|e| e.components == vec![b"a".to_vec(), b"two".to_vec()])
                .unwrap(),
        );
        reordered.entries.insert(b_pos, two_entry);
        assert!(reordered.descriptor_bytes().is_ok());

        // Child under a file object must be rejected.
        let mut child_of_file = valid.clone();
        let one_idx = child_of_file
            .entries
            .iter()
            .position(|e| e.components.last().is_some_and(|c| c == b"one"))
            .unwrap();
        let one_obj = child_of_file.entries[one_idx].object;
        child_of_file.entries.push(NamespaceEntry {
            components: vec![
                b"a".to_vec(),
                b"b".to_vec(),
                b"c".to_vec(),
                b"one".to_vec(),
                b"bad".to_vec(),
            ],
            object: one_obj,
        });
        assert!(child_of_file.descriptor_bytes().is_err());

        // Duplicate sibling path must be rejected.
        let mut dup_path = valid.clone();
        let dup_entry = dup_path.entries[one_idx].clone();
        dup_path.entries.push(dup_entry);
        assert!(dup_path.descriptor_bytes().is_err());

        // Missing intermediate parent must be rejected.
        let mut orphan = valid.clone();
        orphan.entries.push(NamespaceEntry {
            components: vec![b"missing".to_vec(), b"child".to_vec()],
            object: one_obj,
        });
        assert!(orphan.descriptor_bytes().is_err());

        // Corrupted sealed payload must also fail materialize, not just open.
        let payload = &valid.payloads()[0];
        let sealed_path = generation.join("files").join(&payload.digest);
        let mut corrupted = fs::read(&sealed_path).unwrap();
        corrupted[0] ^= 0xff;
        fs::write(&sealed_path, corrupted).unwrap();
        let child = temp.path().join("child_fail");
        assert!(valid.materialize(&generation, &child).is_err());
        assert!(!child.exists());
    }
}
