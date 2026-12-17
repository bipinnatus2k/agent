//! Content blobs: atomic store, idempotent re-store, conflict detection, references.

use agent_archive::{Archive, ArchiveError};

mod common;

use common::{archive, output_ref};

#[test]
fn binary_bytes_round_trip() {
    let (_temp, archive) = archive();
    let reference = output_ref("sha256:bin");
    let bytes: Vec<u8> = (0..=255u8).chain([0x00, 0xff, 0x00]).collect();
    archive.store_blob(&reference, &bytes).expect("store");
    let loaded = archive.load_blob(&reference).expect("load");
    assert_eq!(loaded.as_deref(), Some(bytes.as_slice()));
}

#[test]
fn missing_blob_loads_as_none() {
    let (_temp, archive) = archive();
    let reference = output_ref("sha256:absent");
    assert_eq!(archive.load_blob(&reference).expect("absent"), None);
}

#[test]
fn storing_the_same_bytes_twice_is_ok() {
    let (_temp, archive) = archive();
    let reference = output_ref("sha256:same");
    let bytes = b"identical payload".to_vec();
    archive.store_blob(&reference, &bytes).expect("first");
    archive
        .store_blob(&reference, &bytes)
        .expect("second is Ok");
    assert_eq!(archive.load_blob(&reference).expect("load"), Some(bytes));
}

#[test]
fn different_bytes_under_the_same_reference_conflict() {
    let (_temp, archive) = archive();
    let reference = output_ref("sha256:conflict");
    archive
        .store_blob(&reference, b"original bytes")
        .expect("first store");
    let error = archive
        .store_blob(&reference, b"different bytes")
        .expect_err("conflict");
    match error {
        ArchiveError::BlobConflict {
            reference: ref_value,
            path,
        } => {
            assert_eq!(ref_value, reference);
            assert!(path.starts_with(archive.root()));
        }
        other => panic!("expected BlobConflict, got {other:?}"),
    }
    // The original bytes are untouched; the blob was never overwritten in place.
    assert_eq!(
        archive.load_blob(&reference).expect("load"),
        Some(b"original bytes".to_vec())
    );
}

#[test]
fn content_reference_is_the_sha256_hex_of_the_bytes() {
    let bytes = b"payload".to_vec();
    let reference = Archive::content_reference(&bytes).expect("reference");
    // Independently computed digest of b"payload".
    let expected = {
        use sha2::{Digest, Sha256};
        let digest = Sha256::digest(&bytes);
        digest
            .iter()
            .map(|byte| format!("{byte:02x}"))
            .collect::<String>()
    };
    assert_eq!(
        reference.as_str(),
        format!("sha256:{expected}"),
        "the reference is `sha256:` plus the lowercase hex digest"
    );
}

#[test]
fn content_reference_is_deterministic_and_discriminates() {
    let first = Archive::content_reference(b"content one").expect("first");
    let again = Archive::content_reference(b"content one").expect("again");
    let other = Archive::content_reference(b"content two").expect("other");
    assert_eq!(first, again, "same bytes, same reference");
    assert_ne!(first, other, "different bytes, different reference");
    assert!(first.as_str().starts_with("sha256:"));
    let hex = &first.as_str()["sha256:".len()..];
    assert_eq!(hex.len(), 64, "SHA-256 is 32 bytes of hex");
    assert!(
        hex.bytes()
            .all(|byte| byte.is_ascii_digit() || (b'a'..=b'f').contains(&byte)),
        "hex must be lowercase"
    );
}

#[test]
fn store_then_reference_then_load_round_trips() {
    let (_temp, archive) = archive();
    let bytes = b"the real image bytes".to_vec();
    let reference = Archive::content_reference(&bytes).expect("reference");
    archive.store_blob(&reference, &bytes).expect("store");
    assert_eq!(
        archive.load_blob(&reference).expect("load"),
        Some(bytes),
        "a content reference and its bytes round-trip"
    );
}

#[test]
fn blob_for_traversal_reference_stays_inside_the_root() {
    let (_temp, archive) = archive();
    let root = archive.root().canonicalize().expect("root");
    let reference = output_ref("../../escape");
    archive.store_blob(&reference, b"bytes").expect("store");
    let blobs: Vec<_> = std::fs::read_dir(archive.root().join("blobs"))
        .expect("dir")
        .map(|entry| entry.expect("entry").path())
        .collect();
    assert_eq!(blobs.len(), 1, "one blob file");
    let path = blobs[0].canonicalize().expect("blob file");
    assert!(path.starts_with(&root), "blob escaped the root");
    assert_eq!(
        archive.load_blob(&reference).expect("load"),
        Some(b"bytes".to_vec())
    );
}
