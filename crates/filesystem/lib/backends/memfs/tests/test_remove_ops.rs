use super::*;

#[test]
fn test_unlink_file() {
    let sb = MemFsTestSandbox::new();
    let (entry, handle) = sb.fuse_create_root("doomed.txt").unwrap();
    let handle = handle.unwrap();
    sb.fs
        .release(
            MemFsTestSandbox::ctx(),
            entry.inode,
            0,
            handle,
            false,
            false,
            None,
        )
        .unwrap();
    sb.fs
        .unlink(
            MemFsTestSandbox::ctx(),
            ROOT_INODE,
            &MemFsTestSandbox::cstr("doomed.txt"),
        )
        .unwrap();
    let result = sb.lookup_root("doomed.txt");
    MemFsTestSandbox::assert_errno(result, LINUX_ENOENT);
}

#[test]
fn test_unlink_nonexistent() {
    let sb = MemFsTestSandbox::new();
    let result = sb.fs.unlink(
        MemFsTestSandbox::ctx(),
        ROOT_INODE,
        &MemFsTestSandbox::cstr("ghost.txt"),
    );
    MemFsTestSandbox::assert_errno(result, LINUX_ENOENT);
}

#[test]
fn test_unlink_decrements_nlink() {
    let sb = MemFsTestSandbox::new();
    let (entry, handle) = sb.fuse_create_root("linked.txt").unwrap();
    let handle = handle.unwrap();
    sb.fs
        .release(
            MemFsTestSandbox::ctx(),
            entry.inode,
            0,
            handle,
            false,
            false,
            None,
        )
        .unwrap();

    // Create a hard link.
    sb.fs
        .link(
            MemFsTestSandbox::ctx(),
            entry.inode,
            ROOT_INODE,
            &MemFsTestSandbox::cstr("linked2.txt"),
        )
        .unwrap();

    // nlink should be 2.
    let (st, _) = sb
        .fs
        .getattr(MemFsTestSandbox::ctx(), entry.inode, None)
        .unwrap();
    #[cfg(target_os = "linux")]
    assert_eq!(st.st_nlink, 2);
    #[cfg(target_os = "macos")]
    assert_eq!(st.st_nlink, 2);

    // Unlink one.
    sb.fs
        .unlink(
            MemFsTestSandbox::ctx(),
            ROOT_INODE,
            &MemFsTestSandbox::cstr("linked.txt"),
        )
        .unwrap();

    // nlink should be 1.
    let (st, _) = sb
        .fs
        .getattr(MemFsTestSandbox::ctx(), entry.inode, None)
        .unwrap();
    #[cfg(target_os = "linux")]
    assert_eq!(st.st_nlink, 1);
    #[cfg(target_os = "macos")]
    assert_eq!(st.st_nlink, 1);
}

#[test]
fn test_unlink_last_link() {
    let sb = MemFsTestSandbox::new();
    let (entry, handle) = sb.fuse_create_root("last.txt").unwrap();
    let handle = handle.unwrap();
    sb.fs
        .release(
            MemFsTestSandbox::ctx(),
            entry.inode,
            0,
            handle,
            false,
            false,
            None,
        )
        .unwrap();
    sb.fs
        .unlink(
            MemFsTestSandbox::ctx(),
            ROOT_INODE,
            &MemFsTestSandbox::cstr("last.txt"),
        )
        .unwrap();
    // Forget the lookup ref from create.
    sb.fs.forget(MemFsTestSandbox::ctx(), entry.inode, 1);
    // Node should be evicted: getattr should fail.
    let result = sb.fs.getattr(MemFsTestSandbox::ctx(), entry.inode, None);
    assert!(result.is_err());
}

#[test]
fn test_unlink_open_file() {
    let sb = MemFsTestSandbox::new();
    let (entry, handle) = sb.fuse_create_root("open_unlink.txt").unwrap();
    let handle = handle.unwrap();
    sb.fuse_write(entry.inode, handle, b"still here", 0)
        .unwrap();

    // Unlink while handle is still open.
    sb.fs
        .unlink(
            MemFsTestSandbox::ctx(),
            ROOT_INODE,
            &MemFsTestSandbox::cstr("open_unlink.txt"),
        )
        .unwrap();

    // Handle should still work.
    let data = sb.fuse_read(entry.inode, handle, 1024, 0).unwrap();
    assert_eq!(&data[..], b"still here");

    // Clean up.
    sb.fs
        .release(
            MemFsTestSandbox::ctx(),
            entry.inode,
            0,
            handle,
            false,
            false,
            None,
        )
        .unwrap();
}

#[test]
fn test_rmdir_empty() {
    let sb = MemFsTestSandbox::new();
    sb.fuse_mkdir_root("empty_dir").unwrap();
    sb.fs
        .rmdir(
            MemFsTestSandbox::ctx(),
            ROOT_INODE,
            &MemFsTestSandbox::cstr("empty_dir"),
        )
        .unwrap();
    let result = sb.lookup_root("empty_dir");
    MemFsTestSandbox::assert_errno(result, LINUX_ENOENT);
}

#[test]
fn test_rmdir_nonempty() {
    let sb = MemFsTestSandbox::new();
    let dir = sb.fuse_mkdir_root("full_dir").unwrap();
    sb.fuse_create(dir.inode, "child.txt", 0o644).unwrap();
    let result = sb.fs.rmdir(
        MemFsTestSandbox::ctx(),
        ROOT_INODE,
        &MemFsTestSandbox::cstr("full_dir"),
    );
    MemFsTestSandbox::assert_errno(result, LINUX_ENOTEMPTY);
}

#[test]
fn test_rmdir_file() {
    let sb = MemFsTestSandbox::new();
    sb.fuse_create_root("not_a_dir.txt").unwrap();
    let result = sb.fs.rmdir(
        MemFsTestSandbox::ctx(),
        ROOT_INODE,
        &MemFsTestSandbox::cstr("not_a_dir.txt"),
    );
    // rmdir on a non-directory returns ENOTDIR (Linux errno 20).
    assert!(result.is_err());
}

#[test]
fn test_rmdir_decrements_parent_nlink() {
    let sb = MemFsTestSandbox::new();
    let (st_before, _) = sb
        .fs
        .getattr(MemFsTestSandbox::ctx(), ROOT_INODE, None)
        .unwrap();
    let nlink_before = st_before.st_nlink;

    sb.fuse_mkdir_root("child_dir").unwrap();
    let (st_mid, _) = sb
        .fs
        .getattr(MemFsTestSandbox::ctx(), ROOT_INODE, None)
        .unwrap();
    assert_eq!(st_mid.st_nlink, nlink_before + 1);

    sb.fs
        .rmdir(
            MemFsTestSandbox::ctx(),
            ROOT_INODE,
            &MemFsTestSandbox::cstr("child_dir"),
        )
        .unwrap();
    let (st_after, _) = sb
        .fs
        .getattr(MemFsTestSandbox::ctx(), ROOT_INODE, None)
        .unwrap();
    assert_eq!(st_after.st_nlink, nlink_before);
}

#[test]
fn test_unlink_traversal() {
    let sb = MemFsTestSandbox::new();
    let result = sb.fs.unlink(
        MemFsTestSandbox::ctx(),
        ROOT_INODE,
        &MemFsTestSandbox::cstr(".."),
    );
    MemFsTestSandbox::assert_errno(result, LINUX_EPERM);
}

#[test]
fn test_rename_exchange_cross_parent_updates_parent_nlink() {
    let sb = MemFsTestSandbox::new();

    let dir_a = sb.fuse_mkdir_root("dir_a").unwrap();
    let dir_b = sb.fuse_mkdir_root("dir_b").unwrap();
    let sub = sb.fuse_mkdir(dir_a.inode, "sub", 0o755).unwrap();
    sb.fuse_create(dir_b.inode, "file.txt", 0o644).unwrap();

    // Precondition: dir_a has 1 subdirectory (nlink = 3), dir_b has 0 (nlink = 2).
    let (st_a, _) = sb
        .fs
        .getattr(MemFsTestSandbox::ctx(), dir_a.inode, None)
        .unwrap();
    let (st_b, _) = sb
        .fs
        .getattr(MemFsTestSandbox::ctx(), dir_b.inode, None)
        .unwrap();
    assert_eq!(st_a.st_nlink, 3);
    assert_eq!(st_b.st_nlink, 2);

    // Exchange dir_a/sub (directory) with dir_b/file.txt (regular file).
    sb.fs
        .rename(
            MemFsTestSandbox::ctx(),
            dir_a.inode,
            &MemFsTestSandbox::cstr("sub"),
            dir_b.inode,
            &MemFsTestSandbox::cstr("file.txt"),
            2, // RENAME_EXCHANGE
        )
        .unwrap();

    let (st_a, _) = sb
        .fs
        .getattr(MemFsTestSandbox::ctx(), dir_a.inode, None)
        .unwrap();
    let (st_b, _) = sb
        .fs
        .getattr(MemFsTestSandbox::ctx(), dir_b.inode, None)
        .unwrap();
    assert_eq!(st_a.st_nlink, 2, "dir_a lost a subdirectory");
    assert_eq!(st_b.st_nlink, 3, "dir_b gained a subdirectory");

    // Verify ".." reported by readdir on the moved directory points to dir_b.
    let (dh, _) = sb.fuse_opendir(sub.inode).unwrap();
    let entries = sb
        .fs
        .readdir(MemFsTestSandbox::ctx(), sub.inode, dh.unwrap(), 4096, 0)
        .unwrap();
    let dotdot = entries.iter().find(|e| e.name == b"..").unwrap();
    assert_eq!(dotdot.ino, dir_b.inode);
    sb.fs
        .releasedir(MemFsTestSandbox::ctx(), sub.inode, 0, dh.unwrap())
        .unwrap();

    // Removing the moved directory from dir_b must leave dir_b with nlink == 2 (not 1).
    sb.fs
        .rmdir(
            MemFsTestSandbox::ctx(),
            dir_b.inode,
            &MemFsTestSandbox::cstr("file.txt"),
        )
        .unwrap();
    let (st_b, _) = sb
        .fs
        .getattr(MemFsTestSandbox::ctx(), dir_b.inode, None)
        .unwrap();
    assert_eq!(st_b.st_nlink, 2);

    // Reverse direction: exchange regular file dir_a/sub with directory dir_c/nested.
    let dir_c = sb.fuse_mkdir_root("dir_c").unwrap();
    let nested = sb.fuse_mkdir(dir_c.inode, "nested", 0o755).unwrap();
    sb.fs
        .rename(
            MemFsTestSandbox::ctx(),
            dir_a.inode,
            &MemFsTestSandbox::cstr("sub"),
            dir_c.inode,
            &MemFsTestSandbox::cstr("nested"),
            2, // RENAME_EXCHANGE
        )
        .unwrap();

    let (st_a, _) = sb
        .fs
        .getattr(MemFsTestSandbox::ctx(), dir_a.inode, None)
        .unwrap();
    let (st_c, _) = sb
        .fs
        .getattr(MemFsTestSandbox::ctx(), dir_c.inode, None)
        .unwrap();
    assert_eq!(st_a.st_nlink, 3, "dir_a gained a subdirectory");
    assert_eq!(st_c.st_nlink, 2, "dir_c lost a subdirectory");

    let (dh, _) = sb.fuse_opendir(nested.inode).unwrap();
    let entries = sb
        .fs
        .readdir(MemFsTestSandbox::ctx(), nested.inode, dh.unwrap(), 4096, 0)
        .unwrap();
    assert_eq!(
        entries.iter().find(|e| e.name == b"..").unwrap().ino,
        dir_a.inode
    );
    sb.fs
        .releasedir(MemFsTestSandbox::ctx(), nested.inode, 0, dh.unwrap())
        .unwrap();

    // Directory <-> directory exchange across parents leaves both parent nlinks unchanged.
    let dir_d = sb.fuse_mkdir_root("dir_d").unwrap();
    let other = sb.fuse_mkdir(dir_d.inode, "other", 0o755).unwrap();
    sb.fs
        .rename(
            MemFsTestSandbox::ctx(),
            dir_a.inode,
            &MemFsTestSandbox::cstr("sub"),
            dir_d.inode,
            &MemFsTestSandbox::cstr("other"),
            2, // RENAME_EXCHANGE
        )
        .unwrap();
    let (st_a, _) = sb
        .fs
        .getattr(MemFsTestSandbox::ctx(), dir_a.inode, None)
        .unwrap();
    let (st_d, _) = sb
        .fs
        .getattr(MemFsTestSandbox::ctx(), dir_d.inode, None)
        .unwrap();
    assert_eq!(st_a.st_nlink, 3);
    assert_eq!(st_d.st_nlink, 3);
    let (dh, _) = sb.fuse_opendir(other.inode).unwrap();
    let entries = sb
        .fs
        .readdir(MemFsTestSandbox::ctx(), other.inode, dh.unwrap(), 4096, 0)
        .unwrap();
    assert_eq!(
        entries.iter().find(|e| e.name == b"..").unwrap().ino,
        dir_a.inode
    );
    sb.fs
        .releasedir(MemFsTestSandbox::ctx(), other.inode, 0, dh.unwrap())
        .unwrap();

    // Same-parent directory <-> file exchange leaves parent nlink unchanged.
    sb.fuse_mkdir(dir_c.inode, "local_dir", 0o755).unwrap();
    sb.fs
        .rename(
            MemFsTestSandbox::ctx(),
            dir_c.inode,
            &MemFsTestSandbox::cstr("nested"),
            dir_c.inode,
            &MemFsTestSandbox::cstr("local_dir"),
            2, // RENAME_EXCHANGE
        )
        .unwrap();
    let (st_c, _) = sb
        .fs
        .getattr(MemFsTestSandbox::ctx(), dir_c.inode, None)
        .unwrap();
    assert_eq!(st_c.st_nlink, 3);
}
