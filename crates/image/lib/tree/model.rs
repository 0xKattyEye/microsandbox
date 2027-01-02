use std::collections::{BTreeMap, HashMap, HashSet};
use std::ffi::OsString;
use std::fmt;
use std::io::{Read, Seek, SeekFrom};
use std::path::PathBuf;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

//--------------------------------------------------------------------------------------------------
// Constants
//--------------------------------------------------------------------------------------------------

const DEFAULT_MAX_TOTAL_SIZE: u64 = 10 * 1024 * 1024 * 1024; // 10 GiB
const DEFAULT_MAX_FILE_SIZE: u64 = 5 * 1024 * 1024 * 1024; // 5 GiB
const DEFAULT_MAX_ENTRY_COUNT: u64 = 1_000_000;
const DEFAULT_MAX_PATH_LENGTH: usize = 4096;
const DEFAULT_MAX_PATH_DEPTH: usize = 128;
const DEFAULT_MAX_SYMLINK_TARGET: usize = 4096;

const DEFAULT_DIR_MODE: u16 = 0o755;

/// Overlayfs whiteout: char device with major=0, minor=0 signals deletion.
pub(crate) const WHITEOUT_MAJOR: u32 = 0;
pub(crate) const WHITEOUT_MINOR: u32 = 0;

/// Overlayfs opaque directory xattr: hides all lower-layer entries.
pub(crate) const OPAQUE_XATTR_NAME: &[u8] = b"trusted.overlay.opaque";
pub(crate) const OPAQUE_XATTR_VALUE: &[u8] = b"y";

//--------------------------------------------------------------------------------------------------
// Types
//--------------------------------------------------------------------------------------------------

/// File content storage — either in-memory for small files or spooled to
/// disk for large files to keep memory usage bounded.
#[derive(Clone)]
pub enum FileData {
    /// Small file content held in memory.
    Memory(Vec<u8>),
    /// In-memory content shared by hardlinked regular-file aliases.
    SharedMemory(Arc<[u8]>),
    /// Large file content written to a shared spool file on disk.
    /// Multiple `FileData::Spool` entries can reference different regions
    /// of the same underlying spool file via `Arc`.
    Spool {
        spool: Arc<std::sync::Mutex<std::fs::File>>,
        offset: u64,
        len: u64,
    },
}

impl std::fmt::Debug for FileData {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            FileData::Memory(data) => f.debug_tuple("Memory").field(&data.len()).finish(),
            FileData::SharedMemory(data) => {
                f.debug_tuple("SharedMemory").field(&data.len()).finish()
            }
            FileData::Spool { offset, len, .. } => f
                .debug_struct("Spool")
                .field("offset", offset)
                .field("len", len)
                .finish(),
        }
    }
}

impl PartialEq for FileData {
    fn eq(&self, other: &Self) -> bool {
        match (self, other) {
            (FileData::Memory(a), FileData::Memory(b)) => a == b,
            (FileData::Memory(a), FileData::SharedMemory(b))
            | (FileData::SharedMemory(b), FileData::Memory(a)) => a.as_slice() == b.as_ref(),
            (FileData::SharedMemory(a), FileData::SharedMemory(b)) => a.as_ref() == b.as_ref(),
            _ => false,
        }
    }
}

/// Threshold below which file data is kept in memory (64 KiB).
/// Files at or above this size are spooled to disk during tar ingestion.
pub const SPOOL_THRESHOLD: u64 = 64 * 1024;

/// A writable spool file for large file data during tar ingestion.
pub struct DataSpool {
    file: std::fs::File,
    shared: Arc<std::sync::Mutex<std::fs::File>>,
    offset: u64,
}

pub struct ResourceLimits {
    pub max_total_size: u64,
    pub max_file_size: u64,
    pub max_entry_count: u64,
    pub max_path_length: usize,
    pub max_path_depth: usize,
    pub max_symlink_target: usize,
}

#[derive(Clone)]
pub struct InodeMetadata {
    pub uid: u32,
    pub gid: u32,
    pub mode: u16,
    pub mtime: u64,
    pub mtime_nsec: u32,
}

#[derive(Clone)]
pub struct Xattr {
    pub name: Vec<u8>,
    pub value: Vec<u8>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct RegularFileId(u64);

#[derive(Clone)]
pub enum TreeNode {
    RegularFile(RegularFileNode),
    Directory(DirectoryNode),
    Symlink(SymlinkNode),
    CharDevice(DeviceNode),
    BlockDevice(DeviceNode),
    Fifo(InodeMetadata),
    Socket(InodeMetadata),
}

#[derive(Clone)]
pub struct RegularFileNode {
    pub id: RegularFileId,
    pub metadata: InodeMetadata,
    pub xattrs: Vec<Xattr>,
    pub data: FileData,
    pub nlink: u32,
}

#[derive(Clone)]
pub struct DirectoryNode {
    pub metadata: InodeMetadata,
    pub xattrs: Vec<Xattr>,
    pub entries: BTreeMap<OsString, TreeNode>,
}

#[derive(Clone)]
pub struct SymlinkNode {
    pub metadata: InodeMetadata,
    pub target: Vec<u8>,
}

#[derive(Clone)]
pub struct DeviceNode {
    pub metadata: InodeMetadata,
    pub major: u32,
    pub minor: u32,
}

#[derive(Clone)]
pub struct FileTree {
    pub root: DirectoryNode,
}

#[derive(Debug)]
pub enum FileTreeError {
    PathEmpty,
    PathTraversal(String),
    InvalidPathEncoding(String),
    NotADirectory(String),
    EntryExists(String),
}

//--------------------------------------------------------------------------------------------------
// Methods
//--------------------------------------------------------------------------------------------------

impl FileData {
    /// Total byte length of the file content.
    pub fn len(&self) -> usize {
        match self {
            FileData::Memory(v) => v.len(),
            FileData::SharedMemory(v) => v.len(),
            FileData::Spool { len, .. } => *len as usize,
        }
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Read the entire content into memory. For `Memory` variant this
    /// clones; for `Spool` this reads from disk.
    pub fn read_all(&self) -> std::io::Result<Vec<u8>> {
        match self {
            FileData::Memory(v) => Ok(v.clone()),
            FileData::SharedMemory(v) => Ok(v.to_vec()),
            FileData::Spool { spool, offset, len } => {
                let mut buf = vec![0u8; *len as usize];
                let mut file = spool
                    .lock()
                    .map_err(|_| std::io::Error::other("spool lock poisoned"))?;
                file.seek(SeekFrom::Start(*offset))?;
                file.read_exact(&mut buf)?;
                Ok(buf)
            }
        }
    }

    /// Borrow the in-memory bytes directly (only for `Memory` variant).
    pub fn as_bytes(&self) -> Option<&[u8]> {
        match self {
            FileData::Memory(v) => Some(v),
            FileData::SharedMemory(v) => Some(v),
            FileData::Spool { .. } => None,
        }
    }

    /// Write content to an output writer, reading from spool if needed.
    /// Avoids loading the entire file into memory for large spooled files.
    pub fn write_to(&self, out: &mut impl std::io::Write) -> std::io::Result<()> {
        self.write_range(0, self.len(), out)
    }

    /// Write a byte range of the content to an output writer.
    pub fn write_range(
        &self,
        start: usize,
        len: usize,
        out: &mut impl std::io::Write,
    ) -> std::io::Result<()> {
        match self {
            FileData::Memory(v) => out.write_all(&v[start..start + len]),
            FileData::SharedMemory(v) => out.write_all(&v[start..start + len]),
            FileData::Spool { spool, offset, .. } => {
                let mut file = spool
                    .lock()
                    .map_err(|_| std::io::Error::other("spool lock poisoned"))?;
                file.seek(SeekFrom::Start(*offset + start as u64))?;
                let mut remaining = len;
                let mut buf = [0u8; 65536];
                while remaining > 0 {
                    let to_read = remaining.min(buf.len());
                    file.read_exact(&mut buf[..to_read])?;
                    out.write_all(&buf[..to_read])?;
                    remaining -= to_read;
                }
                Ok(())
            }
        }
    }

    /// Return a shared reference suitable for a hardlinked alias.
    pub fn clone_ref(&mut self) -> FileData {
        match self {
            FileData::Memory(data) => {
                let shared: Arc<[u8]> = std::mem::take(data).into();
                *self = FileData::SharedMemory(Arc::clone(&shared));
                FileData::SharedMemory(shared)
            }
            FileData::SharedMemory(data) => FileData::SharedMemory(Arc::clone(data)),
            FileData::Spool { spool, offset, len } => FileData::Spool {
                spool: Arc::clone(spool),
                offset: *offset,
                len: *len,
            },
        }
    }
}

impl RegularFileId {
    pub fn new() -> Self {
        static NEXT_ID: AtomicU64 = AtomicU64::new(1);
        Self(NEXT_ID.fetch_add(1, Ordering::Relaxed))
    }
}

impl Default for RegularFileId {
    fn default() -> Self {
        Self::new()
    }
}

impl DataSpool {
    /// Create a new spool file at the given path.
    pub fn new(path: &std::path::Path) -> std::io::Result<Self> {
        let file = std::fs::OpenOptions::new()
            .create(true)
            .truncate(true)
            .read(true)
            .write(true)
            .open(path)?;
        let shared = Arc::new(std::sync::Mutex::new(file.try_clone()?));
        Ok(Self {
            file,
            shared,
            offset: 0,
        })
    }

    /// Write data to the spool and return a `FileData::Spool` reference.
    pub fn write_data(&mut self, data: &[u8]) -> std::io::Result<FileData> {
        use std::io::Write;
        let offset = self.offset;
        self.file.write_all(data)?;
        self.offset += data.len() as u64;
        Ok(FileData::Spool {
            spool: Arc::clone(&self.shared),
            offset,
            len: data.len() as u64,
        })
    }

    pub fn current_offset(&self) -> u64 {
        self.offset
    }

    pub fn write_chunk(&mut self, data: &[u8]) -> std::io::Result<()> {
        use std::io::Write;
        self.file.write_all(data)?;
        self.offset += data.len() as u64;
        Ok(())
    }

    pub fn data_ref(&self, offset: u64, len: u64) -> FileData {
        FileData::Spool {
            spool: Arc::clone(&self.shared),
            offset,
            len,
        }
    }
}

impl DirectoryNode {
    pub fn new(metadata: InodeMetadata) -> Self {
        Self {
            metadata,
            xattrs: Vec::new(),
            entries: BTreeMap::new(),
        }
    }

    pub fn entry_count(&self) -> usize {
        self.entries.len()
    }
}

impl Default for FileTree {
    fn default() -> Self {
        Self::new()
    }
}

impl FileTree {
    pub fn new() -> Self {
        Self {
            root: DirectoryNode::new(InodeMetadata::default()),
        }
    }

    pub fn insert(&mut self, path: &[u8], node: TreeNode) -> Result<(), FileTreeError> {
        let mut components = validate_path_components(path)?;
        let Some(mut component) = components.next() else {
            return Err(FileTreeError::PathEmpty);
        };

        // Traverse to the parent directory, borrowing `&OsStr` on existing intermediates
        // so deep path inserts allocate zero OsString keys for already-present directories.
        let mut current = &mut self.root;
        loop {
            let key_ref = component_key(component)?;
            match components.next() {
                Some(next_component) => {
                    current = ensure_child_dir(&mut current.entries, key_ref, component)?;
                    component = next_component;
                }
                None => {
                    // Insert the final node. Directory-over-directory merges metadata
                    // but keeps existing entries. Non-directory replaces non-directory.
                    match current.entries.entry(key_ref.to_os_string()) {
                        std::collections::btree_map::Entry::Vacant(e) => {
                            e.insert(node);
                        }
                        std::collections::btree_map::Entry::Occupied(mut e) => {
                            match (e.get(), &node) {
                                (TreeNode::Directory(_), TreeNode::Directory(_)) => {
                                    if let TreeNode::Directory(existing_dir) = e.get_mut()
                                        && let TreeNode::Directory(new_dir) = node
                                    {
                                        existing_dir.metadata = new_dir.metadata;
                                        existing_dir.xattrs = new_dir.xattrs;
                                    }
                                }
                                (TreeNode::Directory(_), _) => {
                                    let path_str = String::from_utf8_lossy(component).into_owned();
                                    return Err(FileTreeError::EntryExists(path_str));
                                }
                                _ => {
                                    e.insert(node);
                                }
                            }
                        }
                    }
                    return Ok(());
                }
            }
        }
    }

    pub fn get(&self, path: &[u8]) -> Option<&TreeNode> {
        let mut components = PathComponents { remaining: path };
        let mut component = components.next()?;

        let mut current = &self.root;
        for next_component in components {
            if next_component == b".." {
                return None;
            }
            let key_ref = component_key(component).ok()?;
            match current.entries.get(key_ref) {
                Some(TreeNode::Directory(dir)) => {
                    current = dir;
                    component = next_component;
                }
                _ => return None,
            }
        }
        if component == b".." {
            return None;
        }

        let key_ref = component_key(component).ok()?;
        current.entries.get(key_ref)
    }

    pub fn get_mut(&mut self, path: &[u8]) -> Option<&mut TreeNode> {
        let mut components = PathComponents { remaining: path };
        let mut component = components.next()?;

        let mut current = &mut self.root;
        for next_component in components {
            if next_component == b".." {
                return None;
            }
            let key_ref = component_key(component).ok()?;
            match current.entries.get_mut(key_ref) {
                Some(TreeNode::Directory(dir)) => {
                    current = dir;
                    component = next_component;
                }
                _ => return None,
            }
        }
        if component == b".." {
            return None;
        }

        let key_ref = component_key(component).ok()?;
        current.entries.get_mut(key_ref)
    }

    pub fn remove(&mut self, path: &[u8]) -> Option<TreeNode> {
        let mut components = PathComponents { remaining: path };
        let mut component = components.next()?;

        let mut current = &mut self.root;
        for next_component in components {
            if next_component == b".." {
                return None;
            }
            let key_ref = component_key(component).ok()?;
            match current.entries.get_mut(key_ref) {
                Some(TreeNode::Directory(dir)) => {
                    current = dir;
                    component = next_component;
                }
                _ => return None,
            }
        }
        if component == b".." {
            return None;
        }

        let key_ref = component_key(component).ok()?;
        current.entries.remove(key_ref)
    }

    pub fn node_count(&self) -> u64 {
        count_nodes_in_dir(&self.root)
    }

    pub fn total_data_size(&self) -> u64 {
        data_size_in_dir(&self.root)
    }

    pub(crate) fn regular_file_link_counts(&self) -> HashMap<RegularFileId, u32> {
        self.regular_file_link_counts_with_capacity(0)
    }

    fn regular_file_link_counts_with_capacity(
        &self,
        capacity: usize,
    ) -> HashMap<RegularFileId, u32> {
        let mut counts = HashMap::with_capacity(capacity);
        count_regular_links_in_dir(&self.root, &mut counts);
        counts
    }

    pub(crate) fn refresh_regular_nlinks(&mut self) {
        let counts = self.regular_file_link_counts();
        refresh_regular_nlinks_in_dir(&mut self.root, &counts);
    }

    fn refresh_regular_nlinks_with_capacity(&mut self, capacity: usize) {
        let counts = self.regular_file_link_counts_with_capacity(capacity);
        refresh_regular_nlinks_in_dir(&mut self.root, &counts);
    }

    pub fn merge_layer(&mut self, layer: FileTree) {
        merge_directory(&mut self.root, layer.root);
        self.refresh_regular_nlinks();
    }

    /// Strip file data from this tree, keeping only directory structure and metadata.
    ///
    /// After calling this, all `RegularFile` nodes have empty `FileData::Memory(Vec::new())`.
    /// Used to reduce memory after writing a per-layer EROFS while retaining the tree
    /// for fsmeta merge.
    pub fn strip_file_data(&mut self) {
        strip_data_in_dir(&mut self.root);
    }
}

//--------------------------------------------------------------------------------------------------
// Trait Implementations
//--------------------------------------------------------------------------------------------------

impl Default for ResourceLimits {
    fn default() -> Self {
        Self {
            max_total_size: DEFAULT_MAX_TOTAL_SIZE,
            max_file_size: DEFAULT_MAX_FILE_SIZE,
            max_entry_count: DEFAULT_MAX_ENTRY_COUNT,
            max_path_length: DEFAULT_MAX_PATH_LENGTH,
            max_path_depth: DEFAULT_MAX_PATH_DEPTH,
            max_symlink_target: DEFAULT_MAX_SYMLINK_TARGET,
        }
    }
}

impl Default for InodeMetadata {
    fn default() -> Self {
        Self {
            uid: 0,
            gid: 0,
            mode: DEFAULT_DIR_MODE,
            mtime: 0,
            mtime_nsec: 0,
        }
    }
}

impl fmt::Display for FileTreeError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            FileTreeError::PathEmpty => write!(f, "path is empty"),
            FileTreeError::PathTraversal(p) => {
                write!(f, "path traversal attempt: \"..\" in path \"{p}\"")
            }
            FileTreeError::InvalidPathEncoding(p) => {
                write!(f, "path is not valid host encoding: \"{p}\"")
            }
            FileTreeError::NotADirectory(p) => {
                write!(f, "not a directory: \"{p}\"")
            }
            FileTreeError::EntryExists(p) => {
                write!(f, "entry already exists: \"{p}\"")
            }
        }
    }
}

impl std::error::Error for FileTreeError {}

//--------------------------------------------------------------------------------------------------
// Functions
//--------------------------------------------------------------------------------------------------

struct PathComponents<'a> {
    remaining: &'a [u8],
}

impl<'a> Iterator for PathComponents<'a> {
    type Item = &'a [u8];

    fn next(&mut self) -> Option<Self::Item> {
        let bytes = self.remaining;
        let mut start = 0;
        while start < bytes.len() && bytes[start] == b'/' {
            start += 1;
        }
        if start >= bytes.len() {
            self.remaining = &[];
            return None;
        }
        if let Some(rel_slash) = bytes[start..].iter().position(|&b| b == b'/') {
            let end = start + rel_slash;
            self.remaining = &bytes[end + 1..];
            Some(&bytes[start..end])
        } else {
            self.remaining = &[];
            Some(&bytes[start..])
        }
    }
}

/// Validate that `path` has at least one non-empty component and no `".."` traversal segment,
/// without allocating a temporary `Vec`.
fn validate_path_components(path: &[u8]) -> Result<PathComponents<'_>, FileTreeError> {
    let mut has_component = false;
    for component in path.split(|&b| b == b'/') {
        if component.is_empty() {
            continue;
        }
        if component == b".." {
            let path_str = String::from_utf8_lossy(path).into_owned();
            return Err(FileTreeError::PathTraversal(path_str));
        }
        has_component = true;
    }

    if !has_component {
        return Err(FileTreeError::PathEmpty);
    }

    Ok(PathComponents { remaining: path })
}

fn ensure_child_dir<'a>(
    entries: &'a mut BTreeMap<OsString, TreeNode>,
    key_ref: &std::ffi::OsStr,
    component: &[u8],
) -> Result<&'a mut DirectoryNode, FileTreeError> {
    use std::collections::btree_map::Entry;

    match entries.get(key_ref) {
        Some(TreeNode::Directory(_)) => match entries.get_mut(key_ref) {
            Some(TreeNode::Directory(d)) => Ok(d),
            _ => unreachable!(),
        },
        Some(_) => {
            let path_str = String::from_utf8_lossy(component).into_owned();
            Err(FileTreeError::NotADirectory(path_str))
        }
        None => {
            let key = key_ref.to_os_string();
            let dir = TreeNode::Directory(DirectoryNode::new(InodeMetadata::default()));
            Ok(match entries.entry(key) {
                Entry::Vacant(e) => match e.insert(dir) {
                    TreeNode::Directory(d) => d,
                    _ => unreachable!(),
                },
                Entry::Occupied(_) => unreachable!(),
            })
        }
    }
}

#[cfg(unix)]
fn component_key(component: &[u8]) -> Result<&std::ffi::OsStr, FileTreeError> {
    use std::os::unix::ffi::OsStrExt;

    Ok(std::ffi::OsStr::from_bytes(component))
}

#[cfg(not(unix))]
fn component_key(component: &[u8]) -> Result<&std::ffi::OsStr, FileTreeError> {
    std::str::from_utf8(component)
        .map(std::ffi::OsStr::new)
        .map_err(|_| FileTreeError::InvalidPathEncoding(String::from_utf8_lossy(component).into()))
}

fn count_nodes_in_dir(dir: &DirectoryNode) -> u64 {
    let mut count = 0u64;
    for node in dir.entries.values() {
        count += 1;
        if let TreeNode::Directory(child_dir) = node {
            count += count_nodes_in_dir(child_dir);
        }
    }
    count
}

fn data_size_in_dir(dir: &DirectoryNode) -> u64 {
    let mut seen = HashSet::new();
    data_size_in_dir_once(dir, &mut seen)
}

fn data_size_in_dir_once(dir: &DirectoryNode, seen: &mut HashSet<RegularFileId>) -> u64 {
    let mut size = 0u64;
    for node in dir.entries.values() {
        match node {
            TreeNode::RegularFile(file) if seen.insert(file.id) => {
                size += file.data.len() as u64;
            }
            TreeNode::Directory(child_dir) => {
                size += data_size_in_dir_once(child_dir, seen);
            }
            _ => {}
        }
    }
    size
}

fn count_regular_links_in_dir(dir: &DirectoryNode, counts: &mut HashMap<RegularFileId, u32>) {
    for node in dir.entries.values() {
        match node {
            TreeNode::RegularFile(file) => {
                *counts.entry(file.id).or_insert(0) += 1;
            }
            TreeNode::Directory(child_dir) => {
                count_regular_links_in_dir(child_dir, counts);
            }
            _ => {}
        }
    }
}

fn refresh_regular_nlinks_in_dir(dir: &mut DirectoryNode, counts: &HashMap<RegularFileId, u32>) {
    for node in dir.entries.values_mut() {
        match node {
            TreeNode::RegularFile(file) => {
                file.nlink = counts.get(&file.id).copied().unwrap_or(1);
            }
            TreeNode::Directory(child_dir) => {
                refresh_regular_nlinks_in_dir(child_dir, counts);
            }
            _ => {}
        }
    }
}

fn strip_data_in_dir(dir: &mut DirectoryNode) {
    for node in dir.entries.values_mut() {
        match node {
            TreeNode::RegularFile(f) => {
                f.data = FileData::Memory(Vec::new());
            }
            TreeNode::Directory(d) => {
                strip_data_in_dir(d);
            }
            _ => {}
        }
    }
}

/// Structural provenance tree mirroring `DirectoryNode` during layer merging.
///
/// Keeping provenance aligned with the directory hierarchy turns whiteouts,
/// opaque-directory clears, and file/directory replacements from O(W * N)
/// full-map `Path::starts_with` scans into O(removed subtree) local tree ops.
enum ProvenanceNode {
    Directory(BTreeMap<OsString, ProvenanceNode>),
    Leaf(usize),
}

/// Merge multiple layer trees into a single tree with provenance tracking.
///
/// Applies layers bottom-to-top, handling whiteouts and opaque directories.
/// Unlike `merge_layer()`, whiteout entries and opaque xattrs are consumed
/// and NOT propagated — the output is the clean final state.
///
/// Returns the merged tree and a map from file path to source layer index
/// (0-based, bottom-to-top).
pub fn merge_layers_with_provenance(layers: Vec<FileTree>) -> (FileTree, HashMap<PathBuf, usize>) {
    let mut merged = FileTree::new();
    let mut root_prov: BTreeMap<OsString, ProvenanceNode> = BTreeMap::new();

    for (layer_idx, layer) in layers.into_iter().enumerate() {
        merge_directory_entries_with_provenance(
            &mut merged.root,
            layer.root.entries,
            layer_idx,
            &mut root_prov,
        );
    }

    // Strip opaque xattrs from the final merged tree — they are overlayfs
    // directives consumed by the merge, not meaningful in fsmeta.
    strip_opaque_xattrs(&mut merged.root);

    // Flatten structural provenance into the output map in a single pass using
    // one reusable PathBuf and exact pre-sized map capacity, then reuse the
    // exact leaf count to avoid HashMap rehashes when refreshing nlinks.
    let leaf_count = count_provenance_leaves(&root_prov);
    let mut provenance = HashMap::with_capacity(leaf_count);
    let mut path_buf = PathBuf::with_capacity(256);
    flatten_provenance(&root_prov, &mut path_buf, &mut provenance);

    merged.refresh_regular_nlinks_with_capacity(leaf_count);

    (merged, provenance)
}

fn merge_directory_entries_with_provenance(
    base: &mut DirectoryNode,
    layer_entries: BTreeMap<OsString, TreeNode>,
    layer_idx: usize,
    prov_dir: &mut BTreeMap<OsString, ProvenanceNode>,
) {
    for (name, layer_node) in layer_entries {
        // Whiteout: remove target from merged tree and its provenance subtree in O(log D + removed).
        if is_whiteout_device(&layer_node) {
            if base.entries.remove(&name).is_some() {
                prov_dir.remove(&name);
            }
            continue;
        }

        match layer_node {
            TreeNode::Directory(layer_dir) => {
                let opaque = has_opaque_xattr(&layer_dir);

                if matches!(base.entries.get(&name), Some(TreeNode::Directory(_))) {
                    if opaque {
                        if let Some(ProvenanceNode::Directory(existing_prov)) =
                            prov_dir.get_mut(&name)
                        {
                            existing_prov.clear();
                        }
                        if let Some(TreeNode::Directory(base_dir)) = base.entries.get_mut(&name) {
                            base_dir.entries.clear();
                        }
                    }
                    if let Some(TreeNode::Directory(base_dir)) = base.entries.get_mut(&name) {
                        base_dir.metadata = layer_dir.metadata;
                        base_dir.xattrs = layer_dir.xattrs;
                        let child_prov = match prov_dir.entry(name) {
                            std::collections::btree_map::Entry::Occupied(mut e) => {
                                if !matches!(e.get(), ProvenanceNode::Directory(_)) {
                                    e.insert(ProvenanceNode::Directory(BTreeMap::new()));
                                }
                                match e.into_mut() {
                                    ProvenanceNode::Directory(map) => map,
                                    ProvenanceNode::Leaf(_) => unreachable!(),
                                }
                            }
                            std::collections::btree_map::Entry::Vacant(e) => {
                                match e.insert(ProvenanceNode::Directory(BTreeMap::new())) {
                                    ProvenanceNode::Directory(map) => map,
                                    ProvenanceNode::Leaf(_) => unreachable!(),
                                }
                            }
                        };
                        merge_directory_entries_with_provenance(
                            base_dir,
                            layer_dir.entries,
                            layer_idx,
                            child_prov,
                        );
                    }
                } else {
                    // New directory replaces whatever was there (or fills a vacant slot).
                    let prov_sub = build_provenance_subtree(&layer_dir, layer_idx);
                    prov_dir.insert(name.clone(), prov_sub);
                    base.entries.insert(name, TreeNode::Directory(layer_dir));
                }
            }
            other => {
                // Non-directory entry: record provenance (also discards any prior subtree
                // if this leaf replaced an existing directory).
                prov_dir.insert(name.clone(), ProvenanceNode::Leaf(layer_idx));
                base.entries.insert(name, other);
            }
        }
    }
}

fn build_provenance_subtree(dir: &DirectoryNode, layer_idx: usize) -> ProvenanceNode {
    let mut children = BTreeMap::new();
    for (name, child) in &dir.entries {
        match child {
            TreeNode::Directory(child_dir) => {
                children.insert(name.clone(), build_provenance_subtree(child_dir, layer_idx));
            }
            _ => {
                children.insert(name.clone(), ProvenanceNode::Leaf(layer_idx));
            }
        }
    }
    ProvenanceNode::Directory(children)
}

fn count_provenance_leaves(dir: &BTreeMap<OsString, ProvenanceNode>) -> usize {
    let mut count = 0usize;
    for node in dir.values() {
        match node {
            ProvenanceNode::Directory(children) => count += count_provenance_leaves(children),
            ProvenanceNode::Leaf(_) => count += 1,
        }
    }
    count
}

fn flatten_provenance(
    dir: &BTreeMap<OsString, ProvenanceNode>,
    path_buf: &mut PathBuf,
    out: &mut HashMap<PathBuf, usize>,
) {
    for (name, node) in dir {
        path_buf.push(name);
        match node {
            ProvenanceNode::Directory(children) => {
                flatten_provenance(children, path_buf, out);
            }
            ProvenanceNode::Leaf(layer_idx) => {
                out.insert(path_buf.clone(), *layer_idx);
            }
        }
        path_buf.pop();
    }
}

fn strip_opaque_xattrs(dir: &mut DirectoryNode) {
    dir.xattrs
        .retain(|x| !(x.name == OPAQUE_XATTR_NAME && x.value == OPAQUE_XATTR_VALUE));
    for node in dir.entries.values_mut() {
        if let TreeNode::Directory(child_dir) = node {
            strip_opaque_xattrs(child_dir);
        }
    }
}

fn is_whiteout_device(node: &TreeNode) -> bool {
    matches!(node, TreeNode::CharDevice(dev) if dev.major == WHITEOUT_MAJOR && dev.minor == WHITEOUT_MINOR)
}

fn has_opaque_xattr(dir: &DirectoryNode) -> bool {
    dir.xattrs
        .iter()
        .any(|x| x.name == OPAQUE_XATTR_NAME && x.value == OPAQUE_XATTR_VALUE)
}

fn merge_directory(base: &mut DirectoryNode, layer: DirectoryNode) {
    for (name, layer_node) in layer.entries {
        if is_whiteout_device(&layer_node) {
            base.entries.remove(&name);
            continue;
        }

        match layer_node {
            TreeNode::Directory(layer_dir) => {
                let opaque = has_opaque_xattr(&layer_dir);

                match base.entries.get_mut(&name) {
                    Some(TreeNode::Directory(base_dir)) => {
                        if opaque {
                            base_dir.entries.clear();
                        }
                        base_dir.metadata = layer_dir.metadata;
                        base_dir.xattrs = layer_dir.xattrs;
                        merge_directory(
                            base_dir,
                            DirectoryNode {
                                metadata: InodeMetadata::default(),
                                xattrs: Vec::new(),
                                entries: layer_dir.entries,
                            },
                        );
                    }
                    _ => {
                        base.entries.insert(name, TreeNode::Directory(layer_dir));
                    }
                }
            }
            other => {
                base.entries.insert(name, other);
            }
        }
    }
}

//--------------------------------------------------------------------------------------------------
// Tests
//--------------------------------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    fn make_regular_file(data: &[u8]) -> TreeNode {
        make_regular_file_with_id(data, RegularFileId::new())
    }

    fn make_regular_file_with_id(data: &[u8], id: RegularFileId) -> TreeNode {
        TreeNode::RegularFile(RegularFileNode {
            id,
            metadata: InodeMetadata::default(),
            xattrs: Vec::new(),
            data: FileData::Memory(data.to_vec()),
            nlink: 1,
        })
    }

    fn make_directory() -> TreeNode {
        TreeNode::Directory(DirectoryNode::new(InodeMetadata::default()))
    }

    fn make_whiteout() -> TreeNode {
        TreeNode::CharDevice(DeviceNode {
            metadata: InodeMetadata::default(),
            major: 0,
            minor: 0,
        })
    }

    fn make_opaque_directory() -> DirectoryNode {
        DirectoryNode {
            metadata: InodeMetadata::default(),
            xattrs: vec![Xattr {
                name: OPAQUE_XATTR_NAME.to_vec(),
                value: OPAQUE_XATTR_VALUE.to_vec(),
            }],
            entries: BTreeMap::new(),
        }
    }

    #[test]
    fn insert_and_get_file() {
        let mut tree = FileTree::new();
        tree.insert(b"hello.txt", make_regular_file(b"hello world"))
            .unwrap();

        let node = tree.get(b"hello.txt").unwrap();
        match node {
            TreeNode::RegularFile(f) => {
                assert_eq!(f.data, FileData::Memory(b"hello world".to_vec()))
            }
            _ => panic!("expected regular file"),
        }
    }

    #[test]
    fn insert_with_missing_parents_creates_them() {
        let mut tree = FileTree::new();
        tree.insert(b"a/b/c/file.txt", make_regular_file(b"deep"))
            .unwrap();

        // Intermediate directories should exist.
        let node = tree.get(b"a").unwrap();
        assert!(matches!(node, TreeNode::Directory(_)));

        let node = tree.get(b"a/b").unwrap();
        assert!(matches!(node, TreeNode::Directory(_)));

        let node = tree.get(b"a/b/c").unwrap();
        assert!(matches!(node, TreeNode::Directory(_)));

        let node = tree.get(b"a/b/c/file.txt").unwrap();
        assert!(matches!(node, TreeNode::RegularFile(_)));
    }

    #[test]
    fn reject_dotdot_in_path() {
        let mut tree = FileTree::new();
        let result = tree.insert(b"a/../etc/passwd", make_regular_file(b"bad"));
        assert!(matches!(result, Err(FileTreeError::PathTraversal(_))));
    }

    #[test]
    fn merge_layer_replaces_file() {
        let mut base = FileTree::new();
        base.insert(b"config.txt", make_regular_file(b"old"))
            .unwrap();

        let mut layer = FileTree::new();
        layer
            .insert(b"config.txt", make_regular_file(b"new"))
            .unwrap();

        base.merge_layer(layer);

        match base.get(b"config.txt").unwrap() {
            TreeNode::RegularFile(f) => assert_eq!(f.data, FileData::Memory(b"new".to_vec())),
            _ => panic!("expected regular file"),
        }
    }

    #[test]
    fn merge_layer_whiteout_removes_file() {
        let mut base = FileTree::new();
        base.insert(b"dir/secret.txt", make_regular_file(b"sensitive"))
            .unwrap();

        let mut layer = FileTree::new();
        layer.insert(b"dir", make_directory()).unwrap();
        layer.insert(b"dir/secret.txt", make_whiteout()).unwrap();

        base.merge_layer(layer);

        assert!(base.get(b"dir/secret.txt").is_none());
        // The parent directory should still exist.
        assert!(base.get(b"dir").is_some());
    }

    #[test]
    fn merge_layer_opaque_dir_clears_existing_entries() {
        let mut base = FileTree::new();
        base.insert(b"dir/a.txt", make_regular_file(b"a")).unwrap();
        base.insert(b"dir/b.txt", make_regular_file(b"b")).unwrap();

        let mut layer = FileTree::new();
        let mut opaque_dir = make_opaque_directory();
        opaque_dir
            .entries
            .insert(OsString::from("c.txt"), make_regular_file(b"c"));
        layer
            .root
            .entries
            .insert(OsString::from("dir"), TreeNode::Directory(opaque_dir));

        base.merge_layer(layer);

        // Old entries should be gone.
        assert!(base.get(b"dir/a.txt").is_none());
        assert!(base.get(b"dir/b.txt").is_none());
        // New entry should be present.
        match base.get(b"dir/c.txt").unwrap() {
            TreeNode::RegularFile(f) => assert_eq!(f.data, FileData::Memory(b"c".to_vec())),
            _ => panic!("expected regular file"),
        }
    }

    #[test]
    fn node_count_and_data_size() {
        let mut tree = FileTree::new();
        tree.insert(b"a/file1.txt", make_regular_file(b"hello"))
            .unwrap();
        tree.insert(b"a/file2.txt", make_regular_file(b"world!"))
            .unwrap();
        tree.insert(b"b/nested/file3.txt", make_regular_file(b"!"))
            .unwrap();

        // a, a/file1.txt, a/file2.txt, b, b/nested, b/nested/file3.txt = 6
        assert_eq!(tree.node_count(), 6);
        // 5 + 6 + 1 = 12
        assert_eq!(tree.total_data_size(), 12);
    }

    #[test]
    fn data_size_counts_hardlinked_regular_file_once() {
        let mut tree = FileTree::new();
        let file_id = RegularFileId::new();

        tree.insert(b"a.txt", make_regular_file_with_id(b"shared", file_id))
            .unwrap();
        tree.insert(b"b.txt", make_regular_file_with_id(b"shared", file_id))
            .unwrap();

        tree.refresh_regular_nlinks();

        assert_eq!(tree.total_data_size(), b"shared".len() as u64);
        for path in [b"a.txt".as_slice(), b"b.txt".as_slice()] {
            match tree.get(path).unwrap() {
                TreeNode::RegularFile(file) => assert_eq!(file.nlink, 2),
                _ => panic!("expected regular file"),
            }
        }
    }

    #[test]
    fn remove_node() {
        let mut tree = FileTree::new();
        tree.insert(b"a/b.txt", make_regular_file(b"data")).unwrap();
        assert!(tree.get(b"a/b.txt").is_some());

        let removed = tree.remove(b"a/b.txt");
        assert!(removed.is_some());
        assert!(tree.get(b"a/b.txt").is_none());
    }

    #[test]
    fn empty_path_is_rejected() {
        let mut tree = FileTree::new();
        let result = tree.insert(b"", make_regular_file(b"data"));
        assert!(matches!(result, Err(FileTreeError::PathEmpty)));
    }

    #[test]
    fn not_a_directory_error() {
        let mut tree = FileTree::new();
        tree.insert(b"a", make_regular_file(b"file")).unwrap();

        let result = tree.insert(b"a/b", make_regular_file(b"nested"));
        assert!(matches!(result, Err(FileTreeError::NotADirectory(_))));
    }

    #[test]
    fn resource_limits_default() {
        let limits = ResourceLimits::default();
        assert_eq!(limits.max_total_size, 10 * 1024 * 1024 * 1024);
        assert_eq!(limits.max_file_size, 5 * 1024 * 1024 * 1024);
        assert_eq!(limits.max_entry_count, 1_000_000);
        assert_eq!(limits.max_path_length, 4096);
        assert_eq!(limits.max_path_depth, 128);
        assert_eq!(limits.max_symlink_target, 4096);
    }

    #[test]
    fn merge_layers_with_provenance_handles_nested_whiteouts_opaque_dirs_and_prefix_siblings() {
        // Layer 0: base files + sibling prefixes + directory to be replaced by file + file to be replaced by dir
        let mut l0 = FileTree::new();
        l0.insert(b"a/b/old.txt", make_regular_file(b"old"))
            .unwrap();
        l0.insert(b"a/bc/keep.txt", make_regular_file(b"keep"))
            .unwrap();
        l0.insert(b"sub/deep/stale.txt", make_regular_file(b"stale"))
            .unwrap();
        l0.insert(b"opa/old1.txt", make_regular_file(b"o1"))
            .unwrap();
        l0.insert(b"opa/inner/old2.txt", make_regular_file(b"o2"))
            .unwrap();
        l0.insert(b"file_to_dir", make_regular_file(b"f")).unwrap();
        l0.insert(b"dir_to_file/child.txt", make_regular_file(b"c"))
            .unwrap();

        // Layer 1: whiteout a/b (must not touch a/bc), whiteout sub, opaque opa with new child,
        // whiteout non-existent path, replace file_to_dir with dir, replace dir_to_file with file.
        let mut l1 = FileTree::new();
        l1.insert(b"a/b", make_whiteout()).unwrap();
        l1.insert(b"sub", make_whiteout()).unwrap();
        l1.insert(b"nonexistent", make_whiteout()).unwrap();
        let mut opa = make_opaque_directory();
        opa.entries
            .insert(OsString::from("fresh.txt"), make_regular_file(b"fresh"));
        l1.root
            .entries
            .insert(OsString::from("opa"), TreeNode::Directory(opa));
        let mut ftd = DirectoryNode::new(InodeMetadata::default());
        ftd.entries
            .insert(OsString::from("nested.txt"), make_regular_file(b"n"));
        l1.root
            .entries
            .insert(OsString::from("file_to_dir"), TreeNode::Directory(ftd));
        l1.insert(b"dir_to_file", make_regular_file(b"now_file"))
            .unwrap();

        // Layer 2: re-create sub/new.txt under previously whited-out directory, override nothing else
        let mut l2 = FileTree::new();
        l2.insert(b"sub/new.txt", make_regular_file(b"new"))
            .unwrap();

        let (merged, prov) = merge_layers_with_provenance(vec![l0, l1, l2]);

        assert!(merged.get(b"a/b").is_none());
        assert!(merged.get(b"a/b/old.txt").is_none());
        assert!(merged.get(b"a/bc/keep.txt").is_some());
        assert!(merged.get(b"sub/deep/stale.txt").is_none());
        assert!(merged.get(b"sub/new.txt").is_some());
        assert!(merged.get(b"opa/old1.txt").is_none());
        assert!(merged.get(b"opa/inner/old2.txt").is_none());
        assert!(merged.get(b"opa/fresh.txt").is_some());
        assert!(merged.get(b"file_to_dir/nested.txt").is_some());
        assert!(merged.get(b"dir_to_file/child.txt").is_none());
        assert!(matches!(
            merged.get(b"dir_to_file"),
            Some(TreeNode::RegularFile(_))
        ));

        // Opaque xattr must be stripped from merged tree.
        if let Some(TreeNode::Directory(opa_dir)) = merged.get(b"opa") {
            assert!(!has_opaque_xattr(opa_dir));
        } else {
            panic!("expected opa directory");
        }

        assert!(!prov.contains_key(&PathBuf::from("a/b/old.txt")));
        assert!(!prov.contains_key(&PathBuf::from("sub/deep/stale.txt")));
        assert!(!prov.contains_key(&PathBuf::from("opa/old1.txt")));
        assert!(!prov.contains_key(&PathBuf::from("opa/inner/old2.txt")));
        assert!(!prov.contains_key(&PathBuf::from("dir_to_file/child.txt")));
        assert_eq!(prov.get(&PathBuf::from("a/bc/keep.txt")), Some(&0));
        assert_eq!(prov.get(&PathBuf::from("opa/fresh.txt")), Some(&1));
        assert_eq!(prov.get(&PathBuf::from("file_to_dir/nested.txt")), Some(&1));
        assert_eq!(prov.get(&PathBuf::from("dir_to_file")), Some(&1));
        assert_eq!(prov.get(&PathBuf::from("sub/new.txt")), Some(&2));
        assert_eq!(prov.len(), 5);
    }

    #[test]
    fn file_tree_path_edge_cases_match_semantics() {
        let mut tree = FileTree::new();
        assert!(matches!(
            tree.insert(b"", make_regular_file(b"x")),
            Err(FileTreeError::PathEmpty)
        ));
        assert!(matches!(
            tree.insert(b"///", make_regular_file(b"x")),
            Err(FileTreeError::PathEmpty)
        ));
        assert!(tree.get(b"").is_none());
        assert!(tree.get(b"///").is_none());
        assert!(tree.get_mut(b"///").is_none());
        assert!(tree.remove(b"///").is_none());

        tree.insert(b"/a//b/c.txt", make_regular_file(b"v1"))
            .unwrap();
        assert!(tree.get(b"a/b/c.txt").is_some());
        assert!(tree.get(b"/a/b/c.txt/").is_some());
        assert!(tree.get_mut(b"a//b/c.txt").is_some());

        // Overwriting regular file via insert succeeds.
        tree.insert(b"a/b/c.txt", make_regular_file(b"v2")).unwrap();
        match tree.get(b"a/b/c.txt").unwrap() {
            TreeNode::RegularFile(f) => assert_eq!(f.data, FileData::Memory(b"v2".to_vec())),
            _ => panic!("expected regular file"),
        }

        // Traversal is rejected before checking intermediate entry kinds.
        tree.insert(b"plain", make_regular_file(b"leaf")).unwrap();
        assert!(matches!(
            tree.insert(b"plain/../escape", make_regular_file(b"bad")),
            Err(FileTreeError::PathTraversal(_))
        ));
        assert!(tree.get(b"plain/../escape").is_none());
        assert!(tree.get(b"plain/..").is_none());
        assert!(tree.get(b"..").is_none());
        assert!(tree.get(b"a/b/..").is_none());
        assert!(tree.get_mut(b"a/b/..").is_none());
        assert!(tree.remove(b"a/b/..").is_none());

        // Removing existing entry returns it; missing returns None.
        assert!(tree.remove(b"a/b/c.txt").is_some());
        assert!(tree.remove(b"a/b/c.txt").is_none());
    }
}
