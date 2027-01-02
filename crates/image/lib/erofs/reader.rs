//! Minimal EROFS reader for extracting file contents from our own images.
//!
//! Only supports the subset of EROFS that our writer produces:
//! - Extended inodes (64 bytes)
//! - Uncompressed data (FLAT_PLAIN or FLAT_INLINE)
//! - Sorted directory entries (binary search)
//! - No shared xattrs, no compression, no chunks

use std::collections::HashSet;
use std::io::Read;
use std::path::Path;
use std::{fs::File, io, path::PathBuf};

use super::format::{
    EROFS_BLKSIZ, EROFS_DIRENT_SIZE, EROFS_INODE_EXTENDED_SIZE, EROFS_INODE_FLAT_INLINE,
    EROFS_INODE_FLAT_PLAIN, EROFS_NULL_ADDR, EROFS_SUPER_OFFSET, EROFS_XATTR_IBODY_HEADER_SIZE,
    EROFS_XATTR_INDEX_SECURITY, EROFS_XATTR_INDEX_TRUSTED, EROFS_XATTR_INDEX_USER, S_IFBLK,
    S_IFCHR, S_IFDIR, S_IFIFO, S_IFLNK, S_IFMT, S_IFREG, S_IFSOCK, erofs_xattr_align,
};
use crate::path_bytes::os_string_from_bytes;
use crate::tree::{InodeMetadata, Xattr};

//--------------------------------------------------------------------------------------------------
// Constants
//--------------------------------------------------------------------------------------------------

/// Fixed page size for bounded positional read caching (64 KiB).
const CACHE_PAGE_SIZE: usize = 64 * 1024;
/// Hard cap on cached metadata/superblock pages (768 KiB).
const MAX_META_PAGES: usize = 12;
/// Hard cap on cached data-area directory pages (256 KiB), kept separate so
/// repeated directory lookups never evict hot metadata inodes.
const MAX_DIR_PAGES: usize = 4;

//--------------------------------------------------------------------------------------------------
// Types
//--------------------------------------------------------------------------------------------------

struct CachedPage {
    page_idx: u64,
    last_used: u64,
    data: Vec<u8>,
}

/// A handle to an open EROFS image for reading.
pub struct ErofsReader {
    file: File,
    file_len: u64,
    meta_blkaddr: u32,
    root_nid: u32,
    access_clock: u64,
    meta_pages: Vec<CachedPage>,
    dir_pages: Vec<CachedPage>,
    cross_page_buf: Vec<u8>,
    dir_scratch: Vec<u8>,
}

/// Stack-allocated file segments for one EROFS inode (at most 2: full blocks + inline tail).
struct InodeSegments {
    segments: [(u64, u64); 2],
    len: usize,
}

impl InodeSegments {
    fn as_slice(&self) -> &[(u64, u64)] {
        &self.segments[..self.len]
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ErofsEntryKind {
    RegularFile,
    Directory,
    Symlink,
    CharDevice,
    BlockDevice,
    Fifo,
    Socket,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ErofsEntryInfo {
    pub kind: ErofsEntryKind,
    pub opaque: bool,
    pub whiteout: bool,
}

/// A filesystem entry discovered while walking an EROFS image.
#[derive(Clone)]
pub struct ErofsTreeEntry {
    /// Path relative to the image root.
    pub path: PathBuf,
    /// Stable EROFS inode identifier.
    pub nid: u32,
    /// Entry kind.
    pub kind: ErofsEntryKind,
    /// POSIX inode metadata.
    pub metadata: InodeMetadata,
    /// Inline xattrs stored on the inode.
    pub xattrs: Vec<Xattr>,
    /// File or symlink data size.
    pub size: u64,
    /// Device major/minor for device nodes.
    pub rdev: Option<(u32, u32)>,
}

/// Streaming reader for a regular file stored inside an EROFS image.
pub struct ErofsFileDataReader {
    file: File,
    segments: Vec<(u64, u64)>,
    segment_index: usize,
    segment_offset: u64,
}

#[cfg(test)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct ErofsInodeDebugInfo {
    pub nid: u32,
    pub nlink: u32,
    pub size: u64,
    pub data_layout: u8,
}

//--------------------------------------------------------------------------------------------------
// Methods
//--------------------------------------------------------------------------------------------------

impl ErofsReader {
    /// Open an EROFS image by parsing the superblock.
    pub fn new(file: File) -> io::Result<Self> {
        let file_len = file.metadata()?.len();
        let mut sb = [0u8; 128];
        read_exact_at(&file, EROFS_SUPER_OFFSET, &mut sb)?;

        let magic = u32::from_le_bytes([sb[0], sb[1], sb[2], sb[3]]);
        if magic != 0xE0F5_E1E2 {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!("bad EROFS magic: {magic:#x}"),
            ));
        }

        let root_nid = u16::from_le_bytes([sb[0x0E], sb[0x0F]]) as u32;
        let meta_blkaddr = u32::from_le_bytes([sb[0x28], sb[0x29], sb[0x2A], sb[0x2B]]);

        Ok(Self {
            file,
            file_len,
            meta_blkaddr,
            root_nid,
            access_clock: 0,
            meta_pages: Vec::new(),
            dir_pages: Vec::new(),
            cross_page_buf: Vec::new(),
            dir_scratch: Vec::new(),
        })
    }

    /// Read a file by path from the EROFS image. Returns the file data.
    pub fn read_file(&mut self, path: &str) -> io::Result<Vec<u8>> {
        let target_inode = self.lookup_path(path)?;
        if (target_inode.mode & S_IFMT) != S_IFREG {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "target is not a regular file",
            ));
        }
        self.read_inode_data(&target_inode)
    }

    /// Read a symlink target by path from the EROFS image.
    pub fn read_link(&mut self, path: &str) -> io::Result<Vec<u8>> {
        let target_inode = self.lookup_path(path)?;
        if (target_inode.mode & S_IFMT) != S_IFLNK {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "target is not a symlink",
            ));
        }
        self.read_inode_data(&target_inode)
    }

    pub fn entry_info(&mut self, path: &str) -> io::Result<ErofsEntryInfo> {
        let inode = self.lookup_path(path)?;
        let kind = inode_kind(&inode)?;
        let opaque = if kind == ErofsEntryKind::Directory {
            self.inode_is_opaque(&inode)?
        } else {
            false
        };
        let whiteout = kind == ErofsEntryKind::CharDevice && inode.rdev == 0;

        Ok(ErofsEntryInfo {
            kind,
            opaque,
            whiteout,
        })
    }

    /// Walk all entries in the image in stable path order.
    pub fn walk(&mut self) -> io::Result<Vec<ErofsTreeEntry>> {
        let root = self.read_inode(self.root_nid)?;
        let mut entries = Vec::new();
        let mut visited = HashSet::new();
        let mut path_buf = Vec::new();
        self.walk_dir(&root, &mut path_buf, &mut entries, &mut visited)?;
        Ok(entries)
    }

    /// Walk all entries in stable path order, invoking a callback for each entry.
    pub fn walk_entries<E, F>(&mut self, mut visit: F) -> Result<(), E>
    where
        E: From<io::Error>,
        F: FnMut(&mut Self, ErofsTreeEntry) -> Result<(), E>,
    {
        self.walk_entries_with_path_bytes(|reader, _path, entry| visit(reader, entry))
    }

    /// Walk all entries while retaining canonical guest path bytes for internal image pipelines.
    pub(crate) fn walk_entries_with_path_bytes<E, F>(&mut self, mut visit: F) -> Result<(), E>
    where
        E: From<io::Error>,
        F: FnMut(&mut Self, &[u8], ErofsTreeEntry) -> Result<(), E>,
    {
        let root = self.read_inode(self.root_nid)?;
        let mut visited = HashSet::new();
        let mut path_buf = Vec::with_capacity(256);
        self.walk_dir_entries(&root, &mut path_buf, &mut visited, &mut visit)
    }

    /// Stream a regular file's bytes by NID via `write_chunk` using a caller-supplied buffer,
    /// avoiding `File::try_clone` (`dup`) and per-file heap allocations.
    pub(crate) fn copy_file_data_by_nid_with(
        &mut self,
        nid: u32,
        expected_size: u64,
        mut write_chunk: impl FnMut(&[u8]) -> io::Result<()>,
        buf: &mut [u8],
    ) -> io::Result<u64> {
        let inode = self.read_inode(nid)?;
        if (inode.mode & S_IFMT) != S_IFREG {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "target is not a regular file",
            ));
        }
        let _ = self.checked_inode_data_len(&inode)?;
        let segments = self.inode_data_segments(&inode)?;
        let mut written = 0u64;
        for (mut file_offset, mut remaining) in segments.as_slice().iter().copied() {
            while remaining > 0 {
                let to_read = (remaining as usize).min(buf.len());
                read_exact_at(&self.file, file_offset, &mut buf[..to_read])?;
                write_chunk(&buf[..to_read])?;
                file_offset += to_read as u64;
                remaining -= to_read as u64;
                written += to_read as u64;
            }
        }
        if written != expected_size {
            return Err(io::Error::new(
                io::ErrorKind::UnexpectedEof,
                "EROFS regular-file length changed while reconstructing layer",
            ));
        }
        Ok(written)
    }

    /// Create a streaming reader for a regular file inode by NID.
    pub fn file_data_reader(&mut self, nid: u32) -> io::Result<ErofsFileDataReader> {
        let inode = self.read_inode(nid)?;
        if (inode.mode & S_IFMT) != S_IFREG {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "target is not a regular file",
            ));
        }

        Ok(ErofsFileDataReader {
            file: self.file.try_clone()?,
            segments: self.inode_data_segments(&inode)?.as_slice().to_vec(),
            segment_index: 0,
            segment_offset: 0,
        })
    }

    /// Return the block mapping recorded for a regular file in an image produced by our writer.
    ///
    /// Regular files are deliberately emitted as `FLAT_PLAIN`, which lets fsmeta be rebuilt from
    /// a cached EROFS layer without retaining or re-downloading its source tarball.
    pub(crate) fn file_block_mapping(&mut self, nid: u32) -> io::Result<(u32, u64)> {
        let inode = self.read_inode(nid)?;
        if (inode.mode & S_IFMT) != S_IFREG {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "block mapping is available only for regular files",
            ));
        }
        if inode.size == 0 {
            return Ok((EROFS_NULL_ADDR, 0));
        }
        if inode.data_layout != EROFS_INODE_FLAT_PLAIN || inode.startblk_lo == EROFS_NULL_ADDR {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "regular file does not use the expected flat-plain EROFS layout",
            ));
        }
        Ok((inode.startblk_lo, inode.size))
    }

    /// Return metadata and xattrs for the filesystem root directory.
    pub(crate) fn root_directory_metadata(&mut self) -> io::Result<(InodeMetadata, Vec<Xattr>)> {
        let inode = self.read_inode(self.root_nid)?;
        if (inode.mode & S_IFMT) != S_IFDIR {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "EROFS root inode is not a directory",
            ));
        }
        let xattrs = self.read_inode_xattrs_typed(&inode)?;
        Ok((inode.metadata(), xattrs))
    }

    /// Return the inode metadata and xattrs for a path. The mode includes the
    /// file type bits.
    pub fn entry_metadata(&mut self, path: &str) -> io::Result<(InodeMetadata, Vec<Xattr>)> {
        let inode = self.lookup_path(path)?;
        let xattrs = self.read_inode_xattrs_typed(&inode)?;
        Ok((inode.metadata(), xattrs))
    }

    /// Read a symlink target by NID.
    pub fn read_link_by_nid(&mut self, nid: u32) -> io::Result<Vec<u8>> {
        let inode = self.read_inode(nid)?;
        if (inode.mode & S_IFMT) != S_IFLNK {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "target is not a symlink",
            ));
        }
        self.read_inode_data(&inode)
    }

    #[cfg(test)]
    pub(crate) fn inode_debug_info(&mut self, path: &str) -> io::Result<ErofsInodeDebugInfo> {
        let inode = self.lookup_path(path)?;
        Ok(ErofsInodeDebugInfo {
            nid: inode.nid,
            nlink: inode.nlink,
            size: inode.size,
            data_layout: inode.data_layout,
        })
    }

    fn inode_offset(&self, nid: u32) -> u64 {
        (self.meta_blkaddr as u64) * (EROFS_BLKSIZ as u64) + (nid as u64) * 32
    }

    fn find_page_in(pool: &[CachedPage], page_idx: u64) -> Option<(usize, usize)> {
        for (slot, page) in pool.iter().enumerate() {
            if page.page_idx == page_idx {
                return Some((slot, page.data.len()));
            }
        }
        None
    }

    fn load_page_into(
        file: &File,
        file_len: u64,
        pool: &mut Vec<CachedPage>,
        max_pages: usize,
        access_clock: &mut u64,
        page_idx: u64,
    ) -> io::Result<(usize, usize)> {
        *access_clock += 1;
        let tick = *access_clock;
        let page_size = CACHE_PAGE_SIZE as u64;
        let page_offset = page_idx * page_size;
        if page_offset >= file_len {
            return Err(io::Error::new(
                io::ErrorKind::UnexpectedEof,
                "unexpected EOF",
            ));
        }
        let read_len = (file_len - page_offset).min(page_size) as usize;

        let slot = if let Some((idx, _)) = pool
            .iter()
            .enumerate()
            .find(|(_, p)| p.page_idx == page_idx)
        {
            idx
        } else if pool.len() < max_pages {
            let idx = pool.len();
            pool.push(CachedPage {
                page_idx,
                last_used: tick,
                data: vec![0u8; read_len],
            });
            read_exact_at(file, page_offset, &mut pool[idx].data)?;
            return Ok((idx, read_len));
        } else {
            pool.iter()
                .enumerate()
                .min_by_key(|(_, p)| p.last_used)
                .map(|(idx, _)| idx)
                .unwrap_or(0)
        };

        pool[slot].page_idx = page_idx;
        pool[slot].last_used = tick;
        pool[slot].data.resize(read_len, 0);
        read_exact_at(file, page_offset, &mut pool[slot].data)?;
        Ok((slot, read_len))
    }

    /// Locate `[offset, offset + len)` inside either the metadata page pool or (when
    /// `allow_dir_pool` is true) the dedicated directory-data page pool.
    ///
    /// Returns `(in_meta_pool, slot, offset_in_page, avail_in_page)`.
    fn ensure_cached_page(
        &mut self,
        allow_dir_pool: bool,
        offset: u64,
        len: usize,
    ) -> io::Result<(bool, usize, usize, usize)> {
        let end = offset.checked_add(len as u64).ok_or_else(|| {
            io::Error::new(io::ErrorKind::InvalidData, "metadata offset overflow")
        })?;
        if end > self.file_len {
            return Err(io::Error::new(
                io::ErrorKind::UnexpectedEof,
                "unexpected EOF",
            ));
        }
        if len == 0 {
            return Ok((true, 0, 0, 0));
        }

        let page_size = CACHE_PAGE_SIZE as u64;
        let page_idx = offset / page_size;
        let in_page = (offset % page_size) as usize;

        if let Some((slot, page_len)) = Self::find_page_in(&self.meta_pages, page_idx) {
            self.access_clock += 1;
            self.meta_pages[slot].last_used = self.access_clock;
            return Ok((true, slot, in_page, page_len - in_page));
        }

        if allow_dir_pool {
            if let Some((slot, page_len)) = Self::find_page_in(&self.dir_pages, page_idx) {
                self.access_clock += 1;
                self.dir_pages[slot].last_used = self.access_clock;
                return Ok((false, slot, in_page, page_len - in_page));
            }
            let (slot, page_len) = Self::load_page_into(
                &self.file,
                self.file_len,
                &mut self.dir_pages,
                MAX_DIR_PAGES,
                &mut self.access_clock,
                page_idx,
            )?;
            return Ok((false, slot, in_page, page_len - in_page));
        }

        let (slot, page_len) = Self::load_page_into(
            &self.file,
            self.file_len,
            &mut self.meta_pages,
            MAX_META_PAGES,
            &mut self.access_clock,
            page_idx,
        )?;
        Ok((true, slot, in_page, page_len - in_page))
    }

    fn read_meta_slice(&mut self, offset: u64, len: usize) -> io::Result<&[u8]> {
        if len == 0 {
            return Ok(&[]);
        }
        let (in_meta, slot, in_page, avail) = self.ensure_cached_page(false, offset, len)?;
        if len <= avail {
            let pool = if in_meta {
                &self.meta_pages
            } else {
                &self.dir_pages
            };
            return Ok(&pool[slot].data[in_page..in_page + len]);
        }

        // Request spans a 64 KiB page boundary: stitch the pieces into `cross_page_buf`.
        self.cross_page_buf.clear();
        self.cross_page_buf.reserve(len);
        let mut remaining = len;
        let mut cur_offset = offset;
        while remaining > 0 {
            let (in_meta, slot, in_page, avail) = self.ensure_cached_page(false, cur_offset, 1)?;
            let take = remaining.min(avail);
            let pool = if in_meta {
                &self.meta_pages
            } else {
                &self.dir_pages
            };
            self.cross_page_buf
                .extend_from_slice(&pool[slot].data[in_page..in_page + take]);
            cur_offset += take as u64;
            remaining -= take;
        }
        Ok(&self.cross_page_buf[..len])
    }

    fn read_inode(&mut self, nid: u32) -> io::Result<InodeInfo> {
        let offset = self.inode_offset(nid);
        let buf = self.read_meta_slice(offset, EROFS_INODE_EXTENDED_SIZE as usize)?;

        let i_format = u16::from_le_bytes([buf[0], buf[1]]);
        let i_xattr_icount = u16::from_le_bytes([buf[2], buf[3]]);
        let mode = u16::from_le_bytes([buf[4], buf[5]]);
        let size = u64::from_le_bytes([
            buf[8], buf[9], buf[10], buf[11], buf[12], buf[13], buf[14], buf[15],
        ]);
        let i_u = u32::from_le_bytes([buf[16], buf[17], buf[18], buf[19]]);
        let nlink = u32::from_le_bytes([buf[44], buf[45], buf[46], buf[47]]);
        let uid = u32::from_le_bytes([buf[24], buf[25], buf[26], buf[27]]);
        let gid = u32::from_le_bytes([buf[28], buf[29], buf[30], buf[31]]);
        let mtime = u64::from_le_bytes([
            buf[32], buf[33], buf[34], buf[35], buf[36], buf[37], buf[38], buf[39],
        ]);
        let mtime_nsec = u32::from_le_bytes([buf[40], buf[41], buf[42], buf[43]]);

        let data_layout = ((i_format >> 1) & 0x07) as u8;

        // Compute xattr ibody size to know where inline data starts.
        // Formula from EROFS spec: ibody = 12-byte header + (i_xattr_icount - 1) * 4 bytes.
        // The "- 1" accounts for the header occupying the first count unit.
        let xattr_ibody_size = if i_xattr_icount == 0 {
            0u32
        } else {
            12 + ((i_xattr_icount as u32) - 1) * 4
        };

        Ok(InodeInfo {
            nid,
            mode,
            size,
            nlink,
            uid,
            gid,
            mtime,
            mtime_nsec,
            data_layout,
            startblk_lo: i_u,
            rdev: i_u,
            xattr_ibody_size,
        })
    }

    fn lookup_path(&mut self, path: &str) -> io::Result<InodeInfo> {
        let trimmed = path.trim_start_matches('/');
        if trimmed.is_empty() {
            if path == "/" {
                return self.read_inode(self.root_nid);
            }
            return Err(io::Error::new(io::ErrorKind::InvalidInput, "empty path"));
        }

        let mut current_nid = self.root_nid;
        let mut parts = trimmed.split('/').filter(|c| !c.is_empty()).peekable();
        while let Some(component) = parts.next() {
            let inode = self.read_inode(current_nid)?;
            let mode_type = inode.mode & S_IFMT;

            if mode_type != S_IFDIR {
                return Err(io::Error::new(
                    io::ErrorKind::NotFound,
                    format!("not a directory at component '{component}'"),
                ));
            }

            let target_nid = self.lookup_in_dir(&inode, component)?;
            if parts.peek().is_none() {
                return self.read_inode(target_nid);
            }

            current_nid = target_nid;
        }

        Err(io::Error::new(io::ErrorKind::NotFound, "path not found"))
    }

    /// Look up a named entry in a directory inode's data.
    ///
    /// EROFS directory data is organized as self-contained blocks. Each block
    /// starts with a packed array of 12-byte dirent headers, followed by the
    /// concatenated name strings. The first dirent's `nameoff` field divided
    /// by 12 gives the number of dirents in that block (the kernel uses this
    /// same trick). Name lengths are derived from consecutive `nameoff`
    /// values; the last entry's name extends to the end of valid data.
    fn lookup_in_dir(&mut self, dir_inode: &InodeInfo, name: &str) -> io::Result<u32> {
        let blksiz = EROFS_BLKSIZ as usize;
        let target = name.as_bytes();
        let block_count = self.checked_inode_data_len(dir_inode)?.div_ceil(blksiz);
        let mut left = 0usize;
        let mut right = block_count;

        while left < right {
            let mid = (left + right) / 2;
            let (file_offset, len) = self.inode_block_file_range(dir_inode, mid)?;
            if len == 0 {
                return Err(io::Error::new(
                    io::ErrorKind::NotFound,
                    format!("entry '{name}' not found in directory"),
                ));
            }

            let (in_meta, slot, in_page, avail) =
                self.ensure_cached_page(true, file_offset, len)?;
            let block: &[u8] = if len <= avail {
                let pool = if in_meta {
                    &self.meta_pages
                } else {
                    &self.dir_pages
                };
                &pool[slot].data[in_page..in_page + len]
            } else {
                self.read_block_into_scratch(file_offset, len)?;
                &self.dir_scratch[..len]
            };

            let dirent_count = dir_block_dirent_count(block)?;
            let first_name = dirent_name(block, 0, dirent_count)?;
            let last_name = dirent_name(block, dirent_count - 1, dirent_count)?;
            if target < first_name {
                right = mid;
                continue;
            }
            if target > last_name {
                left = mid + 1;
                continue;
            }
            return lookup_in_dir_block(block, dirent_count, target)?.ok_or_else(|| {
                io::Error::new(
                    io::ErrorKind::NotFound,
                    format!("entry '{name}' not found in directory"),
                )
            });
        }

        Err(io::Error::new(
            io::ErrorKind::NotFound,
            format!("entry '{name}' not found in directory"),
        ))
    }

    fn walk_dir(
        &mut self,
        dir_inode: &InodeInfo,
        path_buf: &mut Vec<u8>,
        entries: &mut Vec<ErofsTreeEntry>,
        visited: &mut HashSet<u32>,
    ) -> io::Result<()> {
        if !visited.insert(dir_inode.nid) {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "cycle detected while walking EROFS directory tree",
            ));
        }

        self.visit_dir_entries::<io::Error, _>(dir_inode, &mut |reader, name, nid| {
            if name == b"." || name == b".." {
                return Ok(());
            }

            let prev_len = path_buf.len();
            push_image_path_component(path_buf, name)?;
            let inode = reader.read_inode(nid)?;
            let entry = reader.tree_entry(path_buf, &inode)?;
            let is_dir = entry.kind == ErofsEntryKind::Directory;
            entries.push(entry);

            if is_dir {
                reader.walk_dir(&inode, path_buf, entries, visited)?;
            }
            path_buf.truncate(prev_len);
            Ok(())
        })?;

        Ok(())
    }

    fn walk_dir_entries<E, F>(
        &mut self,
        dir_inode: &InodeInfo,
        path_buf: &mut Vec<u8>,
        visited: &mut HashSet<u32>,
        visit: &mut F,
    ) -> Result<(), E>
    where
        E: From<io::Error>,
        F: FnMut(&mut Self, &[u8], ErofsTreeEntry) -> Result<(), E>,
    {
        if !visited.insert(dir_inode.nid) {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "cycle detected while walking EROFS directory tree",
            )
            .into());
        }

        self.visit_dir_entries::<E, _>(dir_inode, &mut |reader, name, nid| {
            if name == b"." || name == b".." {
                return Ok(());
            }

            let prev_len = path_buf.len();
            push_image_path_component(path_buf, name)?;
            let inode = reader.read_inode(nid)?;
            let entry = reader.tree_entry(path_buf, &inode)?;
            let is_dir = entry.kind == ErofsEntryKind::Directory;
            visit(reader, path_buf, entry)?;

            if is_dir {
                reader.walk_dir_entries(&inode, path_buf, visited, visit)?;
            }
            path_buf.truncate(prev_len);
            Ok(())
        })?;

        Ok(())
    }

    fn visit_dir_entries<E, F>(&mut self, dir_inode: &InodeInfo, visit: &mut F) -> Result<(), E>
    where
        E: From<io::Error>,
        F: FnMut(&mut Self, &[u8], u32) -> Result<(), E>,
    {
        if (dir_inode.mode & S_IFMT) != S_IFDIR {
            return Err(
                io::Error::new(io::ErrorKind::InvalidInput, "target is not a directory").into(),
            );
        }

        let blksiz = EROFS_BLKSIZ as usize;
        let size = self.checked_inode_data_len(dir_inode)?;
        if size == 0 {
            return Ok(());
        }
        let block_count = size.div_ceil(blksiz);

        let use_page_cache = dir_inode.data_layout != EROFS_INODE_FLAT_PLAIN;
        for block_index in 0..block_count {
            let (file_offset, len) = self.inode_block_file_range(dir_inode, block_index)?;
            if len == 0 {
                continue;
            }
            if use_page_cache {
                self.visit_dir_block_cached(file_offset, len, visit)?;
            } else {
                self.visit_dir_block_direct(file_offset, len, visit)?;
            }
        }

        Ok(())
    }

    fn visit_dir_block_cached<E, F>(
        &mut self,
        file_offset: u64,
        len: usize,
        visit: &mut F,
    ) -> Result<(), E>
    where
        E: From<io::Error>,
        F: FnMut(&mut Self, &[u8], u32) -> Result<(), E>,
    {
        let mut block_buf = std::mem::take(&mut self.dir_scratch);
        block_buf.clear();
        let load_res = (|| -> io::Result<()> {
            let mut remaining = len;
            let mut cur_offset = file_offset;
            while remaining > 0 {
                let (in_meta, slot, in_page, avail) =
                    self.ensure_cached_page(true, cur_offset, 1)?;
                let take = remaining.min(avail);
                let pool = if in_meta {
                    &self.meta_pages
                } else {
                    &self.dir_pages
                };
                block_buf.extend_from_slice(&pool[slot].data[in_page..in_page + take]);
                cur_offset += take as u64;
                remaining -= take;
            }
            Ok(())
        })();

        let res = match load_res {
            Ok(()) => self.visit_dir_block_buf(&mut block_buf, visit),
            Err(e) => Err(e.into()),
        };
        self.dir_scratch = block_buf;
        res
    }

    fn visit_dir_block_direct<E, F>(
        &mut self,
        file_offset: u64,
        len: usize,
        visit: &mut F,
    ) -> Result<(), E>
    where
        E: From<io::Error>,
        F: FnMut(&mut Self, &[u8], u32) -> Result<(), E>,
    {
        let mut block_buf = std::mem::take(&mut self.dir_scratch);
        block_buf.resize(len, 0);
        let res = match read_exact_at(&self.file, file_offset, &mut block_buf) {
            Ok(()) => self.visit_dir_block_buf(&mut block_buf, visit),
            Err(e) => Err(e.into()),
        };
        self.dir_scratch = block_buf;
        res
    }

    fn visit_dir_block_buf<E, F>(&mut self, block_buf: &mut [u8], visit: &mut F) -> Result<(), E>
    where
        E: From<io::Error>,
        F: FnMut(&mut Self, &[u8], u32) -> Result<(), E>,
    {
        let dirent_count = dir_block_dirent_count(block_buf)?;
        for idx in 0..dirent_count {
            let name = dirent_name(block_buf, idx, dirent_count)?;
            if name.is_empty() {
                continue;
            }
            visit(self, name, dirent_nid(block_buf, idx)?)?;
        }
        Ok(())
    }

    fn read_block_into_scratch(&mut self, file_offset: u64, len: usize) -> io::Result<()> {
        self.dir_scratch.resize(len, 0);
        read_exact_at(&self.file, file_offset, &mut self.dir_scratch)
    }

    fn tree_entry(&mut self, path: &[u8], inode: &InodeInfo) -> io::Result<ErofsTreeEntry> {
        let kind = inode_kind(inode)?;
        let rdev = if matches!(
            kind,
            ErofsEntryKind::CharDevice | ErofsEntryKind::BlockDevice
        ) {
            Some(decode_dev(inode.rdev))
        } else {
            None
        };

        Ok(ErofsTreeEntry {
            path: PathBuf::from(os_string_from_bytes(path)?),
            nid: inode.nid,
            kind,
            metadata: inode.metadata(),
            xattrs: self.read_inode_xattrs_typed(inode)?,
            size: inode.size,
            rdev,
        })
    }

    fn read_inode_data(&mut self, inode: &InodeInfo) -> io::Result<Vec<u8>> {
        let size = self.checked_inode_data_len(inode)?;
        if size == 0 {
            return Ok(Vec::new());
        }

        let blksiz = EROFS_BLKSIZ as usize;

        match inode.data_layout {
            EROFS_INODE_FLAT_PLAIN => {
                if inode.startblk_lo == EROFS_NULL_ADDR {
                    return Ok(Vec::new());
                }
                let data_offset = (inode.startblk_lo as u64) * (EROFS_BLKSIZ as u64);
                let mut data = vec![0u8; size];
                read_exact_at(&self.file, data_offset, &mut data)?;
                Ok(data)
            }
            EROFS_INODE_FLAT_INLINE => {
                let full_blocks = size / blksiz;
                let full_bytes = full_blocks * blksiz;
                let tail_size = size - full_bytes;
                let mut data = vec![0u8; size];

                // Read full blocks from data area directly into destination buffer.
                if full_bytes > 0 && inode.startblk_lo != EROFS_NULL_ADDR {
                    let data_offset = (inode.startblk_lo as u64) * (EROFS_BLKSIZ as u64);
                    read_exact_at(&self.file, data_offset, &mut data[..full_bytes])?;
                }

                // Read inline tail from metadata cache (zero syscalls on cache hit).
                if tail_size > 0 {
                    let inline_offset = self.inode_offset(inode.nid)
                        + EROFS_INODE_EXTENDED_SIZE as u64
                        + inode.xattr_ibody_size as u64;
                    let tail = self.read_meta_slice(inline_offset, tail_size)?;
                    data[full_bytes..].copy_from_slice(tail);
                }

                Ok(data)
            }
            _ => Err(io::Error::new(
                io::ErrorKind::Unsupported,
                format!("unsupported data layout: {}", inode.data_layout),
            )),
        }
    }

    fn inode_block_file_range(
        &self,
        inode: &InodeInfo,
        block_index: usize,
    ) -> io::Result<(u64, usize)> {
        let blksiz = EROFS_BLKSIZ as usize;
        let size = self.checked_inode_data_len(inode)?;
        let start = block_index.checked_mul(blksiz).ok_or_else(|| {
            io::Error::new(io::ErrorKind::InvalidData, "directory block overflow")
        })?;
        if start >= size {
            return Ok((0, 0));
        }
        let len = (size - start).min(blksiz);
        let segments = self.inode_data_segments(inode)?;
        let mut logical_start = 0usize;
        for &(file_offset, seg_len) in segments.as_slice() {
            let seg_len = seg_len as usize;
            let logical_end = logical_start + seg_len;
            if start < logical_end && start >= logical_start {
                let delta = start - logical_start;
                return Ok((file_offset + delta as u64, len.min(seg_len - delta)));
            }
            logical_start = logical_end;
        }
        Ok((0, 0))
    }

    fn checked_inode_data_len(&self, inode: &InodeInfo) -> io::Result<usize> {
        if inode.size > self.file_len {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "inode data size exceeds EROFS image size",
            ));
        }

        usize::try_from(inode.size).map_err(|_| {
            io::Error::new(
                io::ErrorKind::InvalidData,
                "inode data size does not fit in memory",
            )
        })
    }

    fn inode_data_segments(&self, inode: &InodeInfo) -> io::Result<InodeSegments> {
        let size = inode.size;
        if size == 0 {
            return Ok(InodeSegments {
                segments: [(0, 0); 2],
                len: 0,
            });
        }

        let blksiz = EROFS_BLKSIZ as u64;
        match inode.data_layout {
            EROFS_INODE_FLAT_PLAIN => {
                if inode.startblk_lo == EROFS_NULL_ADDR {
                    Ok(InodeSegments {
                        segments: [(0, 0); 2],
                        len: 0,
                    })
                } else {
                    Ok(InodeSegments {
                        segments: [((inode.startblk_lo as u64) * blksiz, size), (0, 0)],
                        len: 1,
                    })
                }
            }
            EROFS_INODE_FLAT_INLINE => {
                let full_blocks = size / blksiz;
                let tail_size = size % blksiz;
                let mut segments = [(0, 0); 2];
                let mut len = 0;
                if full_blocks > 0 && inode.startblk_lo != EROFS_NULL_ADDR {
                    segments[len] = ((inode.startblk_lo as u64) * blksiz, full_blocks * blksiz);
                    len += 1;
                }
                if tail_size > 0 {
                    segments[len] = (
                        self.inode_offset(inode.nid)
                            + EROFS_INODE_EXTENDED_SIZE as u64
                            + inode.xattr_ibody_size as u64,
                        tail_size,
                    );
                    len += 1;
                }
                Ok(InodeSegments { segments, len })
            }
            _ => Err(io::Error::new(
                io::ErrorKind::Unsupported,
                format!("unsupported data layout: {}", inode.data_layout),
            )),
        }
    }

    fn inode_is_opaque(&mut self, inode: &InodeInfo) -> io::Result<bool> {
        if inode.xattr_ibody_size == 0 {
            return Ok(false);
        }
        let total = inode.xattr_ibody_size as usize;
        if total < EROFS_XATTR_IBODY_HEADER_SIZE as usize {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "xattr ibody smaller than header",
            ));
        }
        let ibody_start = self.inode_offset(inode.nid) + EROFS_INODE_EXTENDED_SIZE as u64;
        let ibody = self.read_meta_slice(ibody_start, total)?;
        let mut remaining = &ibody[EROFS_XATTR_IBODY_HEADER_SIZE as usize..];

        while !remaining.is_empty() {
            if remaining.len() < 4 {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    "truncated xattr entry header",
                ));
            }
            let name_len = remaining[0] as usize;
            let name_index = remaining[1];
            let value_len = u16::from_le_bytes([remaining[2], remaining[3]]) as usize;
            let entry_size = 4 + name_len + value_len;
            let aligned_size = erofs_xattr_align(entry_size);
            if aligned_size > remaining.len() {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    "xattr entry exceeds ibody size",
                ));
            }
            if name_index == EROFS_XATTR_INDEX_TRUSTED
                && &remaining[4..4 + name_len] == b"overlay.opaque"
                && &remaining[4 + name_len..4 + name_len + value_len] == b"y"
            {
                return Ok(true);
            }
            remaining = &remaining[aligned_size..];
        }

        Ok(false)
    }

    fn read_inode_xattrs_typed(&mut self, inode: &InodeInfo) -> io::Result<Vec<Xattr>> {
        if inode.xattr_ibody_size == 0 {
            return Ok(Vec::new());
        }

        let total = inode.xattr_ibody_size as usize;
        if total < EROFS_XATTR_IBODY_HEADER_SIZE as usize {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "xattr ibody smaller than header",
            ));
        }

        let ibody_start = self.inode_offset(inode.nid) + EROFS_INODE_EXTENDED_SIZE as u64;
        let ibody = self.read_meta_slice(ibody_start, total)?;
        let mut remaining = &ibody[EROFS_XATTR_IBODY_HEADER_SIZE as usize..];
        let mut xattrs = Vec::new();

        while !remaining.is_empty() {
            if remaining.len() < 4 {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    "truncated xattr entry header",
                ));
            }

            let name_len = remaining[0] as usize;
            let name_index = remaining[1];
            let value_len = u16::from_le_bytes([remaining[2], remaining[3]]) as usize;
            let entry_size = 4 + name_len + value_len;
            let aligned_size = erofs_xattr_align(entry_size);

            if aligned_size > remaining.len() {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    "xattr entry exceeds ibody size",
                ));
            }

            let suffix = &remaining[4..4 + name_len];
            let value_slice = &remaining[4 + name_len..4 + name_len + value_len];

            let prefix: &[u8] = match name_index {
                EROFS_XATTR_INDEX_USER => b"user.",
                EROFS_XATTR_INDEX_TRUSTED => b"trusted.",
                EROFS_XATTR_INDEX_SECURITY => b"security.",
                other => {
                    return Err(io::Error::new(
                        io::ErrorKind::InvalidData,
                        format!("unsupported xattr name index: {other}"),
                    ));
                }
            };

            let mut name = Vec::with_capacity(prefix.len() + name_len);
            name.extend_from_slice(prefix);
            name.extend_from_slice(suffix);
            let value = value_slice.to_vec();

            xattrs.push(Xattr { name, value });
            remaining = &remaining[aligned_size..];
        }

        Ok(xattrs)
    }
}

//--------------------------------------------------------------------------------------------------
// Types: Internal
//--------------------------------------------------------------------------------------------------

struct InodeInfo {
    nid: u32,
    mode: u16,
    size: u64,
    #[allow(dead_code)]
    nlink: u32,
    uid: u32,
    gid: u32,
    mtime: u64,
    mtime_nsec: u32,
    data_layout: u8,
    startblk_lo: u32,
    rdev: u32,
    xattr_ibody_size: u32,
}

impl InodeInfo {
    fn metadata(&self) -> InodeMetadata {
        InodeMetadata {
            uid: self.uid,
            gid: self.gid,
            mode: self.mode,
            mtime: self.mtime,
            mtime_nsec: self.mtime_nsec,
        }
    }
}

impl ErofsTreeEntry {
    /// Return true if this directory carries the overlay opaque marker.
    pub fn is_opaque(&self) -> bool {
        self.xattrs
            .iter()
            .any(|x| x.name == b"trusted.overlay.opaque" && x.value == b"y")
    }
}

impl Read for ErofsFileDataReader {
    fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
        if buf.is_empty() {
            return Ok(0);
        }

        while self.segment_index < self.segments.len() {
            let (offset, len) = self.segments[self.segment_index];
            if self.segment_offset >= len {
                self.segment_index += 1;
                self.segment_offset = 0;
                continue;
            }

            let remaining = (len - self.segment_offset) as usize;
            let to_read = remaining.min(buf.len());
            let read = read_at_file(
                &self.file,
                &mut buf[..to_read],
                offset + self.segment_offset,
            )?;
            self.segment_offset += read as u64;
            return Ok(read);
        }

        Ok(0)
    }
}

//--------------------------------------------------------------------------------------------------
// Functions
//--------------------------------------------------------------------------------------------------

/// Append one EROFS directory entry onto `path_buf` using the image's canonical separator.
///
/// Image paths belong to the Linux guest namespace, so host-native path joining
/// must not turn `/` into `\` when materialization runs on Windows.
fn push_image_path_component(path_buf: &mut Vec<u8>, name: &[u8]) -> io::Result<()> {
    if name.is_empty() || name.contains(&b'/') || name.contains(&0) {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "EROFS directory entry contains an invalid name",
        ));
    }

    if !path_buf.is_empty() {
        path_buf.push(b'/');
    }
    path_buf.extend_from_slice(name);
    Ok(())
}

fn read_exact_at(file: &File, offset: u64, mut buf: &mut [u8]) -> io::Result<()> {
    let mut current_offset = offset;
    while !buf.is_empty() {
        let read = read_at_file(file, buf, current_offset)?;
        if read == 0 {
            return Err(io::Error::new(
                io::ErrorKind::UnexpectedEof,
                "unexpected EOF",
            ));
        }
        current_offset += read as u64;
        buf = &mut buf[read..];
    }

    Ok(())
}

#[cfg(unix)]
fn read_at_file(file: &File, buf: &mut [u8], offset: u64) -> io::Result<usize> {
    use std::os::unix::fs::FileExt;

    file.read_at(buf, offset)
}

#[cfg(windows)]
fn read_at_file(file: &File, buf: &mut [u8], offset: u64) -> io::Result<usize> {
    use std::os::windows::fs::FileExt;

    file.seek_read(buf, offset)
}

fn dir_block_dirent_count(block: &[u8]) -> io::Result<usize> {
    if block.len() < EROFS_DIRENT_SIZE as usize {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "directory block smaller than one dirent",
        ));
    }

    let first_nameoff = u16::from_le_bytes([block[8], block[9]]) as usize;
    let dirent_size = EROFS_DIRENT_SIZE as usize;
    if first_nameoff < dirent_size
        || !first_nameoff.is_multiple_of(dirent_size)
        || first_nameoff > block.len()
    {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "invalid first dirent name offset",
        ));
    }

    Ok(first_nameoff / dirent_size)
}

fn dirent_name(block: &[u8], idx: usize, dirent_count: usize) -> io::Result<&[u8]> {
    let dirent_size = EROFS_DIRENT_SIZE as usize;
    let dirent_off = idx
        .checked_mul(dirent_size)
        .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidData, "dirent offset overflow"))?;

    if idx >= dirent_count || dirent_off + dirent_size > block.len() {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "dirent index out of bounds",
        ));
    }

    let nameoff = u16::from_le_bytes([block[dirent_off + 8], block[dirent_off + 9]]) as usize;
    let mut name_end = if idx + 1 < dirent_count {
        let next_off = dirent_off + dirent_size;
        u16::from_le_bytes([block[next_off + 8], block[next_off + 9]]) as usize
    } else {
        block.len()
    };

    if nameoff > name_end || name_end > block.len() {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "dirent name range out of bounds",
        ));
    }

    while name_end > nameoff && block[name_end - 1] == 0 {
        name_end -= 1;
    }

    Ok(&block[nameoff..name_end])
}

fn dirent_nid(block: &[u8], idx: usize) -> io::Result<u32> {
    let dirent_size = EROFS_DIRENT_SIZE as usize;
    let dirent_off = idx
        .checked_mul(dirent_size)
        .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidData, "dirent offset overflow"))?;
    if dirent_off + dirent_size > block.len() {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "dirent NID out of bounds",
        ));
    }

    let nid = u64::from_le_bytes([
        block[dirent_off],
        block[dirent_off + 1],
        block[dirent_off + 2],
        block[dirent_off + 3],
        block[dirent_off + 4],
        block[dirent_off + 5],
        block[dirent_off + 6],
        block[dirent_off + 7],
    ]);
    u32::try_from(nid)
        .map_err(|_| io::Error::new(io::ErrorKind::InvalidData, "dirent NID overflow"))
}

fn lookup_in_dir_block(
    block: &[u8],
    dirent_count: usize,
    target: &[u8],
) -> io::Result<Option<u32>> {
    let mut left = 0usize;
    let mut right = dirent_count;

    while left < right {
        let mid = (left + right) / 2;
        match target.cmp(dirent_name(block, mid, dirent_count)?) {
            std::cmp::Ordering::Less => right = mid,
            std::cmp::Ordering::Greater => left = mid + 1,
            std::cmp::Ordering::Equal => return dirent_nid(block, mid).map(Some),
        }
    }

    Ok(None)
}

fn inode_kind(inode: &InodeInfo) -> io::Result<ErofsEntryKind> {
    match inode.mode & S_IFMT {
        S_IFREG => Ok(ErofsEntryKind::RegularFile),
        S_IFDIR => Ok(ErofsEntryKind::Directory),
        S_IFLNK => Ok(ErofsEntryKind::Symlink),
        S_IFCHR => Ok(ErofsEntryKind::CharDevice),
        S_IFBLK => Ok(ErofsEntryKind::BlockDevice),
        S_IFIFO => Ok(ErofsEntryKind::Fifo),
        S_IFSOCK => Ok(ErofsEntryKind::Socket),
        other => Err(io::Error::new(
            io::ErrorKind::InvalidData,
            format!("unsupported inode mode type: {other:#o}"),
        )),
    }
}

fn decode_dev(encoded: u32) -> (u32, u32) {
    let major = (encoded >> 8) & 0x0000_0fff;
    let minor = (encoded & 0x0000_00ff) | ((encoded >> 12) & 0xffff_ff00);
    (major, minor)
}

/// Read a file from an EROFS image file on disk.
pub fn read_file_from_erofs(image_path: &Path, file_path: &str) -> io::Result<Vec<u8>> {
    let file = std::fs::File::open(image_path)?;
    let mut reader = ErofsReader::new(file)?;
    reader.read_file(file_path)
}

pub fn entry_info_from_erofs(image_path: &Path, file_path: &str) -> io::Result<ErofsEntryInfo> {
    let file = std::fs::File::open(image_path)?;
    let mut reader = ErofsReader::new(file)?;
    reader.entry_info(file_path)
}

//--------------------------------------------------------------------------------------------------
// Tests
//--------------------------------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use std::{fs::File, io, path::PathBuf};

    use tempfile::tempdir;

    use super::ErofsReader;
    use crate::{
        erofs::write_erofs,
        path_bytes::path_bytes,
        tree::{FileData, FileTree, InodeMetadata, RegularFileId, RegularFileNode, TreeNode},
    };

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

    #[test]
    fn lookup_path_resolves_large_multi_block_directory() {
        let mut tree = FileTree::new();
        for i in 0..5000 {
            let path = format!("dir/file-{i:04}.txt");
            tree.insert(path.as_bytes(), make_regular_file(b"x"))
                .expect("insert file");
        }

        let output_dir = tempdir().expect("tempdir");
        let output = output_dir.path().join("large-dir.erofs");
        write_erofs(&tree, &output).expect("write erofs");

        let file = File::open(&output).expect("open erofs");
        let mut reader = ErofsReader::new(file).expect("reader");

        assert_eq!(reader.read_file("/dir/file-0000.txt").expect("first"), b"x");
        assert_eq!(
            reader.read_file("/dir/file-2500.txt").expect("middle"),
            b"x"
        );
        assert_eq!(reader.read_file("/dir/file-4999.txt").expect("last"), b"x");

        let err = reader
            .entry_info("/dir/file-9999.txt")
            .expect_err("missing entry should fail");
        assert_eq!(err.kind(), io::ErrorKind::NotFound);
    }

    #[test]
    fn walk_uses_guest_separators_on_every_host() {
        let mut tree = FileTree::new();
        tree.insert(b"etc/passwd", make_regular_file(b"root:x:0:0"))
            .expect("insert nested file");

        let output_dir = tempdir().expect("tempdir");
        let output = output_dir.path().join("nested.erofs");
        write_erofs(&tree, &output).expect("write erofs");

        let file = File::open(&output).expect("open erofs");
        let mut reader = ErofsReader::new(file).expect("reader");
        let paths = reader
            .walk()
            .expect("walk erofs")
            .into_iter()
            .map(|entry| path_bytes(&entry.path).to_vec())
            .collect::<Vec<_>>();

        assert!(paths.iter().any(|path| path == b"etc/passwd"));
        assert!(!paths.iter().any(|path| path == b"etc\\passwd"));

        let mut byte_paths = Vec::new();
        reader
            .walk_entries_with_path_bytes::<io::Error, _>(|_, path, _| {
                byte_paths.push(path.to_vec());
                Ok(())
            })
            .expect("walk erofs with canonical bytes");
        assert!(byte_paths.iter().any(|path| path == b"etc/passwd"));
        assert!(!byte_paths.iter().any(|path| path == b"etc\\passwd"));
    }

    #[test]
    fn hardlinked_regular_files_share_inode_and_data_blocks() {
        let mut tree = FileTree::new();
        let file_id = RegularFileId::new();

        tree.insert(b"alpha", make_regular_file_with_id(b"shared", file_id))
            .expect("insert alpha");
        tree.insert(b"beta", make_regular_file_with_id(b"shared", file_id))
            .expect("insert beta");

        let output_dir = tempdir().expect("tempdir");
        let output = output_dir.path().join("hardlinks.erofs");
        let data_map = write_erofs(&tree, &output).expect("write erofs");
        let alpha_path = PathBuf::from("alpha");
        let beta_path = PathBuf::from("beta");

        assert_eq!(
            data_map
                .file_blocks
                .get(&alpha_path)
                .copied()
                .expect("alpha data map"),
            data_map
                .file_blocks
                .get(&beta_path)
                .copied()
                .expect("beta data map")
        );

        let file = File::open(&output).expect("open erofs");
        let mut reader = ErofsReader::new(file).expect("reader");
        let alpha = reader.inode_debug_info("/alpha").expect("alpha inode");
        let beta = reader.inode_debug_info("/beta").expect("beta inode");

        assert_eq!(alpha.nid, beta.nid);
        assert_eq!(alpha.nlink, 2);
        assert_eq!(beta.nlink, 2);
        assert_eq!(alpha.size, b"shared".len() as u64);
        assert_eq!(reader.read_file("/alpha").expect("read alpha"), b"shared");
        assert_eq!(reader.read_file("/beta").expect("read beta"), b"shared");
    }

    #[test]
    fn two_tier_page_cache_handles_cross_64k_boundary_and_large_xattrs() {
        use crate::erofs::ErofsEntryKind;
        use crate::tree::{DirectoryNode, SymlinkNode, Xattr};

        let mut tree = FileTree::new();
        let large_val = vec![b'V'; 700];
        let mut opaque_dir = DirectoryNode::new(InodeMetadata {
            mode: 0o755,
            ..Default::default()
        });
        opaque_dir.xattrs.push(Xattr {
            name: b"trusted.overlay.opaque".to_vec(),
            value: b"y".to_vec(),
        });
        tree.insert(b"opaque", TreeNode::Directory(opaque_dir))
            .expect("insert opaque dir");
        tree.insert(
            b"whiteout",
            TreeNode::CharDevice(crate::tree::DeviceNode {
                metadata: InodeMetadata::default(),
                major: 0,
                minor: 0,
            }),
        )
        .expect("insert whiteout");

        // Populate enough entries so metadata spans multiple 64 KiB pages and crosses boundaries.
        let mut expected = Vec::new();
        for i in 0..450u32 {
            let p = format!("opaque/entry_{i:04}.bin");
            let data = format!("payload-{i:04}-inline").into_bytes();
            let xattrs = if i % 5 == 0 {
                vec![Xattr {
                    name: b"user.big_meta".to_vec(),
                    value: large_val.clone(),
                }]
            } else {
                Vec::new()
            };
            tree.insert(
                p.as_bytes(),
                TreeNode::RegularFile(RegularFileNode {
                    id: RegularFileId::new(),
                    metadata: InodeMetadata {
                        mode: 0o644,
                        ..Default::default()
                    },
                    xattrs,
                    data: FileData::Memory(data.clone()),
                    nlink: 1,
                }),
            )
            .expect("insert regular file");
            expected.push((p, data));
        }
        tree.insert(
            b"opaque/sym",
            TreeNode::Symlink(SymlinkNode {
                metadata: InodeMetadata {
                    mode: 0o777,
                    ..Default::default()
                },
                target: b"entry_0000.bin".to_vec(),
            }),
        )
        .expect("insert symlink");

        let dir = tempdir().expect("tempdir");
        let output = dir.path().join("multi_page.erofs");
        write_erofs(&tree, &output).expect("write erofs");

        let mut reader = ErofsReader::new(File::open(&output).expect("open")).expect("reader");
        let opaque_info = reader.entry_info("/opaque").expect("opaque info");
        assert_eq!(opaque_info.kind, ErofsEntryKind::Directory);
        assert!(opaque_info.opaque);

        let wo_info = reader.entry_info("/whiteout").expect("whiteout info");
        assert_eq!(wo_info.kind, ErofsEntryKind::CharDevice);
        assert!(wo_info.whiteout);

        assert_eq!(
            reader.read_link("/opaque/sym").expect("read link"),
            b"entry_0000.bin"
        );

        let walked = reader.walk().expect("walk");
        assert_eq!(walked.len(), 453);
        assert!(
            walked
                .iter()
                .any(|e| e.xattrs.iter().any(|x| x.value == large_val))
        );

        for (path, data) in expected.iter().step_by(11) {
            assert_eq!(reader.read_file(path).expect("read file").as_slice(), data);
        }
        assert_eq!(
            reader.read_file("/opaque/missing").unwrap_err().kind(),
            io::ErrorKind::NotFound
        );
    }

    #[test]
    fn multi_block_flat_plain_directory_lookup_and_walk() {
        let mut tree = FileTree::new();
        let mut expected = Vec::new();
        // 400 entries in a single directory guarantees multi-block FLAT_PLAIN directory data.
        for i in 0..400u32 {
            let name = format!("bigdir/item_{i:04}_with_longer_name_for_multiblock");
            let data = format!("v{i}").into_bytes();
            tree.insert(
                name.as_bytes(),
                TreeNode::RegularFile(RegularFileNode {
                    id: RegularFileId::new(),
                    metadata: InodeMetadata {
                        mode: 0o644,
                        ..Default::default()
                    },
                    xattrs: Vec::new(),
                    data: FileData::Memory(data.clone()),
                    nlink: 1,
                }),
            )
            .expect("insert");
            expected.push((name, data));
        }

        let dir = tempdir().expect("tempdir");
        let output = dir.path().join("multiblock_dir.erofs");
        write_erofs(&tree, &output).expect("write erofs");

        let mut reader = ErofsReader::new(File::open(&output).expect("open")).expect("reader");
        let walked = reader.walk().expect("walk");
        assert_eq!(walked.len(), 401);

        for (path, data) in expected.iter().step_by(13) {
            assert_eq!(reader.read_file(path).expect("read").as_slice(), data);
        }
        assert_eq!(
            reader.read_file("/bigdir/nonexistent").unwrap_err().kind(),
            io::ErrorKind::NotFound
        );
    }
}
