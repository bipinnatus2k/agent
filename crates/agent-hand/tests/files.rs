//! File operations: read ranges, write with parent creation, edit, images, listings, confinement.

mod common;

use agent_hand::{
    EditFileRequest, EntryKind, Hand, HandError, LineRange, ListDirRequest, ReadFileRequest,
    ReadImageRequest, WriteFileRequest, image_mime_type,
};
use common::TempRoot;

#[tokio::test]
async fn reads_whole_file_and_line_ranges() {
    let root = TempRoot::new("read");
    root.write("notes.txt", "one\ntwo\nthree\nfour\nfive\n");
    let hand = root.hand();

    let whole = hand
        .read_file(ReadFileRequest {
            path: "notes.txt".into(),
            lines: None,
        })
        .await
        .expect("read whole file");
    assert_eq!(whole.text, "one\ntwo\nthree\nfour\nfive\n");
    assert_eq!(whole.total_lines, 5);
    assert_eq!(whole.total_bytes, 24);
    assert!(whole.whole_file);

    let middle = hand
        .read_file(ReadFileRequest {
            path: "notes.txt".into(),
            lines: Some(LineRange::new(2, 3)),
        })
        .await
        .expect("read range");
    assert_eq!(middle.text, "two\nthree\n");
    assert_eq!(middle.total_lines, 5);
    assert!(!middle.whole_file);

    let tail = hand
        .read_file(ReadFileRequest {
            path: "notes.txt".into(),
            lines: Some(LineRange::from(4)),
        })
        .await
        .expect("read tail");
    assert_eq!(tail.text, "four\nfive\n");

    // A range that runs past the end is clipped, not an error.
    let clipped = hand
        .read_file(ReadFileRequest {
            path: "notes.txt".into(),
            lines: Some(LineRange::new(4, 99)),
        })
        .await
        .expect("read clipped range");
    assert_eq!(clipped.text, "four\nfive\n");
}

#[tokio::test]
async fn read_handles_a_missing_final_newline() {
    let root = TempRoot::new("read-nonewline");
    root.write("no-newline.txt", "alpha\nbeta");
    let hand = root.hand();

    let last = hand
        .read_file(ReadFileRequest {
            path: "no-newline.txt".into(),
            lines: Some(LineRange::from(2)),
        })
        .await
        .expect("read last line");
    assert_eq!(last.text, "beta");
    assert_eq!(last.total_lines, 2);
}

#[tokio::test]
async fn read_rejects_bad_ranges() {
    let root = TempRoot::new("read-bad-range");
    root.write("file.txt", "a\nb\n");
    let hand = root.hand();

    let zero = hand
        .read_file(ReadFileRequest {
            path: "file.txt".into(),
            lines: Some(LineRange::new(0, 1)),
        })
        .await;
    assert!(matches!(zero, Err(HandError::InvalidLineRange { .. })));

    let reversed = hand
        .read_file(ReadFileRequest {
            path: "file.txt".into(),
            lines: Some(LineRange::new(2, 1)),
        })
        .await;
    assert!(matches!(reversed, Err(HandError::InvalidLineRange { .. })));

    let past_end = hand
        .read_file(ReadFileRequest {
            path: "file.txt".into(),
            lines: Some(LineRange::from(9)),
        })
        .await;
    assert!(matches!(
        past_end,
        Err(HandError::LineRangeOutOfBounds { .. })
    ));
}

#[tokio::test]
async fn read_reports_missing_files_and_directories() {
    let root = TempRoot::new("read-missing");
    std::fs::create_dir_all(root.path().join("sub")).expect("create sub");
    let hand = root.hand();

    let missing = hand
        .read_file(ReadFileRequest {
            path: "nope.txt".into(),
            lines: None,
        })
        .await;
    assert!(matches!(missing, Err(HandError::NotFound { .. })));

    let directory = hand
        .read_file(ReadFileRequest {
            path: "sub".into(),
            lines: None,
        })
        .await;
    assert!(matches!(directory, Err(HandError::NotAFile { .. })));
}

#[tokio::test]
async fn write_creates_parent_directories() {
    let root = TempRoot::new("write-parents");
    let hand = root.hand();

    let outcome = hand
        .write_file(WriteFileRequest {
            path: "a/b/c/deep.txt".into(),
            contents: "hello".to_owned(),
            create_parents: true,
        })
        .await
        .expect("write with parents");
    assert!(outcome.created);
    assert_eq!(outcome.bytes_written, 5);
    assert_eq!(outcome.created_dirs.len(), 3);
    assert!(root.path().join("a/b/c/deep.txt").is_file());
    assert_eq!(root.read("a/b/c/deep.txt"), "hello");

    // Writing again does not claim to have created anything.
    let again = hand
        .write_file(WriteFileRequest {
            path: "a/b/c/deep.txt".into(),
            contents: "bye".to_owned(),
            create_parents: true,
        })
        .await
        .expect("overwrite");
    assert!(!again.created);
    assert!(again.created_dirs.is_empty());
    assert_eq!(root.read("a/b/c/deep.txt"), "bye");
}

#[tokio::test]
async fn write_without_create_parents_fails_cleanly() {
    let root = TempRoot::new("write-no-parents");
    let hand = root.hand();

    let result = hand
        .write_file(WriteFileRequest {
            path: "missing/dir/file.txt".into(),
            contents: "x".to_owned(),
            create_parents: false,
        })
        .await;
    assert!(matches!(result, Err(HandError::Io { .. })));
    assert!(!root.path().join("missing").exists());
}

#[tokio::test]
async fn edit_replaces_a_unique_string() {
    let root = TempRoot::new("edit-unique");
    root.write("src.txt", "let x = 1;\nlet y = 2;\n");
    let hand = root.hand();

    let outcome = hand
        .edit_file(EditFileRequest {
            path: "src.txt".into(),
            old: "let y = 2;".to_owned(),
            new: "let y = 42;".to_owned(),
            replace_all: false,
        })
        .await
        .expect("edit unique");
    assert_eq!(outcome.replacements, 1);
    assert_eq!(root.read("src.txt"), "let x = 1;\nlet y = 42;\n");
}

#[tokio::test]
async fn edit_fails_without_modifying_when_text_is_absent() {
    let root = TempRoot::new("edit-missing");
    let original = "alpha\nbeta\n";
    root.write("src.txt", original);
    let hand = root.hand();

    let result = hand
        .edit_file(EditFileRequest {
            path: "src.txt".into(),
            old: "gamma".to_owned(),
            new: "delta".to_owned(),
            replace_all: false,
        })
        .await;
    assert!(matches!(result, Err(HandError::EditNotFound { .. })));
    assert_eq!(root.read("src.txt"), original);
}

#[tokio::test]
async fn edit_fails_without_modifying_when_text_is_ambiguous() {
    let root = TempRoot::new("edit-ambiguous");
    let original = "same\nsame\n";
    root.write("src.txt", original);
    let hand = root.hand();

    let result = hand
        .edit_file(EditFileRequest {
            path: "src.txt".into(),
            old: "same".to_owned(),
            new: "other".to_owned(),
            replace_all: false,
        })
        .await;
    match result {
        Err(HandError::EditAmbiguous { occurrences, .. }) => assert_eq!(occurrences, 2),
        other => panic!("expected EditAmbiguous, got {other:?}"),
    }
    assert_eq!(root.read("src.txt"), original);
}

#[tokio::test]
async fn edit_replace_all_changes_every_occurrence() {
    let root = TempRoot::new("edit-all");
    root.write("src.txt", "same\nsame\n");
    let hand = root.hand();

    let outcome = hand
        .edit_file(EditFileRequest {
            path: "src.txt".into(),
            old: "same".to_owned(),
            new: "other".to_owned(),
            replace_all: true,
        })
        .await
        .expect("edit all");
    assert_eq!(outcome.replacements, 2);
    assert_eq!(root.read("src.txt"), "other\nother\n");
}

#[tokio::test]
async fn edit_rejects_an_empty_old_string() {
    let root = TempRoot::new("edit-empty");
    root.write("src.txt", "content");
    let hand = root.hand();

    let result = hand
        .edit_file(EditFileRequest {
            path: "src.txt".into(),
            old: String::new(),
            new: "x".to_owned(),
            replace_all: false,
        })
        .await;
    assert!(matches!(result, Err(HandError::InvalidEdit { .. })));
    assert_eq!(root.read("src.txt"), "content");
}

#[tokio::test]
async fn read_image_returns_bytes_and_a_guessed_mime_type() {
    let root = TempRoot::new("image");
    let png: Vec<u8> = vec![0x89, b'P', b'N', b'G', 0x0D, 0x0A, 0x1A, 0x0A, 0, 1, 2, 3];
    root.write("pictures/shot.PNG", &png);
    root.write("pictures/photo.jpeg", b"not really a jpeg");
    root.write("pictures/archive.bin", b"\x00\x01");
    let hand = root.hand();

    let image = hand
        .read_image(ReadImageRequest {
            path: "pictures/shot.PNG".into(),
        })
        .await
        .expect("read png");
    assert_eq!(image.mime_type, "image/png");
    assert_eq!(image.bytes, png);

    let jpeg = hand
        .read_image(ReadImageRequest {
            path: "pictures/photo.jpeg".into(),
        })
        .await
        .expect("read jpeg");
    assert_eq!(jpeg.mime_type, "image/jpeg");

    let unknown = hand
        .read_image(ReadImageRequest {
            path: "pictures/archive.bin".into(),
        })
        .await
        .expect("read bin");
    assert_eq!(unknown.mime_type, "application/octet-stream");
}

#[test]
fn image_mime_detection_covers_common_types() {
    use std::path::Path;
    assert_eq!(image_mime_type(Path::new("a.png")), "image/png");
    assert_eq!(image_mime_type(Path::new("a.JPG")), "image/jpeg");
    assert_eq!(image_mime_type(Path::new("a.gif")), "image/gif");
    assert_eq!(image_mime_type(Path::new("a.webp")), "image/webp");
    assert_eq!(image_mime_type(Path::new("a.svg")), "image/svg+xml");
    assert_eq!(image_mime_type(Path::new("a")), "application/octet-stream");
    assert_eq!(
        image_mime_type(Path::new("a.txt")),
        "application/octet-stream"
    );
}

#[tokio::test]
async fn lists_a_directory_in_name_order() {
    let root = TempRoot::new("list");
    root.write("dir/b.txt", "b");
    root.write("dir/a.txt", "a");
    std::fs::create_dir_all(root.path().join("dir/sub")).expect("create sub");
    let hand = root.hand();

    let listing = hand
        .list_dir(ListDirRequest { path: "dir".into() })
        .await
        .expect("list dir");
    let names: Vec<&str> = listing
        .entries
        .iter()
        .map(|entry| entry.name.as_str())
        .collect();
    assert_eq!(names, ["a.txt", "b.txt", "sub"]);
    assert_eq!(listing.entries[0].kind, EntryKind::File);
    assert_eq!(listing.entries[0].size, Some(1));
    assert_eq!(listing.entries[2].kind, EntryKind::Dir);
    assert_eq!(listing.entries[2].size, None);
}

#[tokio::test]
async fn path_escape_attempts_are_refused() {
    let root = TempRoot::new("escape");
    let hand = root.hand();
    let outside = root
        .path()
        .parent()
        .expect("parent")
        .join(format!("agent-hand-outside-{}", std::process::id()));

    let cases: Vec<std::path::PathBuf> = vec![
        "../secret.txt".into(),
        "../../etc/passwd".into(),
        "sub/../../secret.txt".into(),
        outside.clone(),
        outside.join("nested.txt"),
    ];

    for path in cases {
        let result = hand
            .read_file(ReadFileRequest {
                path: path.clone(),
                lines: None,
            })
            .await;
        assert!(
            matches!(result, Err(HandError::PathEscapesRoot { .. })),
            "expected PathEscapesRoot for {}, got {result:?}",
            path.display()
        );

        let write = hand
            .write_file(WriteFileRequest {
                path: path.clone(),
                contents: "nope".to_owned(),
                create_parents: true,
            })
            .await;
        assert!(
            matches!(write, Err(HandError::PathEscapesRoot { .. })),
            "expected PathEscapesRoot for write {}, got {write:?}",
            path.display()
        );
    }
    assert!(!outside.exists());
}

#[cfg(windows)]
#[tokio::test]
async fn windows_drive_and_unc_paths_are_refused() {
    let root = TempRoot::new("escape-windows");
    let hand = root.hand();

    // A path on the system drive, a UNC share, a verbatim path, a rooted path with no drive, a
    // `..` escape, and a different drive. Each is refused, whether as an escape or as an
    // unusable path.
    let root_drive = root
        .path()
        .components()
        .next()
        .map(|prefix| prefix.as_os_str().to_string_lossy().into_owned())
        .unwrap_or_default();
    let other_drive = if root_drive.eq_ignore_ascii_case("D:") {
        "C:"
    } else {
        "D:"
    };

    let cases: Vec<std::path::PathBuf> = vec![
        "C:/Windows/System32/drivers/etc/hosts".into(),
        "\\\\server\\share\\file.txt".into(),
        "\\\\?\\C:\\Windows\\win.ini".into(),
        "\\Windows\\win.ini".into(),
        "..\\..\\Windows\\win.ini".into(),
        format!("{root_drive}escape-relative.txt").into(),
        format!("{other_drive}/escape.txt").into(),
    ];

    for path in cases {
        let result = hand
            .read_file(ReadFileRequest {
                path: path.clone(),
                lines: None,
            })
            .await;
        assert!(
            matches!(
                result,
                Err(HandError::PathEscapesRoot { .. } | HandError::InvalidPath { .. })
            ),
            "expected the path to be refused, got {result:?} for {}",
            path.display()
        );
    }
}

#[cfg(windows)]
#[tokio::test]
async fn windows_absolute_paths_inside_the_root_are_allowed_regardless_of_case() {
    let root = TempRoot::new("inside-windows");
    root.write("case/File.TXT", "content");
    let hand = root.hand();

    let upper = root.path().join("case").join("file.txt");
    let by_absolute = hand
        .read_file(ReadFileRequest {
            path: upper,
            lines: None,
        })
        .await
        .expect("absolute path inside the root, differing in case");
    assert_eq!(by_absolute.text, "content");
}

#[cfg(windows)]
#[tokio::test]
async fn windows_absolute_paths_through_a_junction_are_allowed() {
    let root = TempRoot::new("inside-junction");
    root.write("real/file.txt", "content");
    let alias = TempRoot::new("junction-alias");
    let link = alias.path().join("link");
    let status = std::process::Command::new("cmd")
        .args(["/C", "mklink", "/J"])
        .arg(&link)
        .arg(root.path().join("real"))
        .status()
        .expect("run mklink");
    assert!(status.success(), "could not create a directory junction");

    let hand = root.hand();
    let by_junction = hand
        .read_file(ReadFileRequest {
            path: link.join("file.txt"),
            lines: None,
        })
        .await
        .expect("absolute path inside the root through a junction");
    assert_eq!(by_junction.text, "content");
}

#[cfg(unix)]
#[tokio::test]
async fn absolute_paths_through_a_symlink_into_the_root_are_allowed() {
    let root = TempRoot::new("inside-symlink");
    root.write("real/file.txt", "content");
    let alias = TempRoot::new("symlink-alias");
    let link = alias.path().join("link");
    std::os::unix::fs::symlink(root.path().join("real"), &link).expect("create symlink");

    let hand = root.hand();
    let by_link = hand
        .read_file(ReadFileRequest {
            path: link.join("file.txt"),
            lines: None,
        })
        .await
        .expect("absolute path inside the root through a symlink");
    assert_eq!(by_link.text, "content");
}

#[tokio::test]
async fn absolute_paths_inside_the_root_are_allowed() {
    let root = TempRoot::new("inside-absolute");
    root.write("inside.txt", "yes");
    let hand = root.hand();

    let resolved = hand.resolve_path("inside.txt").expect("resolve");
    assert!(resolved.ends_with("inside.txt"));

    let by_absolute = hand
        .read_file(ReadFileRequest {
            path: resolved,
            lines: None,
        })
        .await
        .expect("absolute path inside the root");
    assert_eq!(by_absolute.text, "yes");

    // A `.` and `..` that cancel out stays inside the root, so this is a plain not-found.
    let normalized = hand
        .read_file(ReadFileRequest {
            path: "a/../inside.txt".into(),
            lines: None,
        })
        .await;
    assert!(
        normalized.is_ok(),
        "a/../inside.txt must resolve to the root's inside.txt, got {normalized:?}"
    );
    assert_eq!(normalized.expect("read").text, "yes");
}

#[tokio::test]
async fn an_empty_path_is_rejected() {
    let root = TempRoot::new("empty-path");
    let hand = root.hand();

    let result = hand
        .read_file(ReadFileRequest {
            path: String::new().into(),
            lines: None,
        })
        .await;
    assert!(matches!(result, Err(HandError::InvalidPath { .. })));
}

#[tokio::test]
async fn a_missing_root_is_reported() {
    let root = TempRoot::new("bad-root");
    let missing = root.path().join("does-not-exist");
    let result = agent_hand::LocalHand::new(&missing);
    assert!(matches!(result, Err(HandError::Root { .. })));
}

#[test]
fn resolving_a_directory_root_works() {
    let root = TempRoot::new("resolve-root");
    let hand = root.hand();
    assert!(hand.root().is_dir());
}
