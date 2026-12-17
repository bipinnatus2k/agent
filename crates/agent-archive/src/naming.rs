//! Safe, injective, case-insensitively collision-free file names.
//!
//! Conversation ids and output references may contain any character, including `/`, `:`, spaces,
//! control characters and characters Windows forbids in file names. They must also never escape
//! the archive directory or collide on a case-insensitive file system.
//!
//! The encoding is:
//!
//! * a leading `x` (so an empty value still has a name, and no name can be a Windows reserved
//!   device name such as `CON` or `NUL`);
//! * lowercase ASCII letters, digits, `_` and `-` are kept as-is;
//! * every other UTF-8 byte becomes `%XX` with two uppercase hexadecimal digits (including `.`,
//!   `/`, `\`, `:`, `%`, spaces and all non-ASCII bytes).
//!
//! The leading `x` plus the percent escapes make the encoding injective and reversible. Because
//! the only uppercase characters an encoded name can contain are hexadecimal digits after `%`,
//! two different values never map to the same name even when compared case-insensitively. The
//! alphabet contains no dots, slashes, backslashes, colons, spaces or control characters, so the
//! result is always one safe file-name component and can never be a reserved device name or end
//! in a dot or space.

const PREFIX: char = 'x';

/// Encodes an arbitrary id or reference as one safe file-name component.
pub(crate) fn encode_name(raw: &str) -> String {
    const HEX: &[u8; 16] = b"0123456789ABCDEF";
    let mut encoded = String::with_capacity(1 + raw.len());
    encoded.push(PREFIX);
    for &byte in raw.as_bytes() {
        if matches!(byte, b'a'..=b'z' | b'0'..=b'9' | b'_' | b'-') {
            encoded.push(char::from(byte));
        } else {
            encoded.push('%');
            encoded.push(char::from(HEX[usize::from(byte >> 4)]));
            encoded.push(char::from(HEX[usize::from(byte & 0x0f)]));
        }
    }
    encoded
}

/// Decodes a name produced by [`encode_name`]; used to prove reversibility in tests.
#[cfg(test)]
fn decode_name(encoded: &str) -> Option<String> {
    let rest = encoded.strip_prefix(PREFIX)?;
    let bytes = rest.as_bytes();
    let mut decoded = Vec::with_capacity(bytes.len());
    let mut index = 0;
    while index < bytes.len() {
        match bytes[index] {
            b'%' => {
                let high = hex_digit(*bytes.get(index + 1)?)?;
                let low = hex_digit(*bytes.get(index + 2)?)?;
                decoded.push((high << 4) | low);
                index += 3;
            }
            byte @ (b'a'..=b'z' | b'0'..=b'9' | b'_' | b'-') => {
                decoded.push(byte);
                index += 1;
            }
            _ => return None,
        }
    }
    String::from_utf8(decoded).ok()
}

#[cfg(test)]
fn hex_digit(byte: u8) -> Option<u8> {
    match byte {
        b'0'..=b'9' => Some(byte - b'0'),
        b'A'..=b'F' => Some(byte - b'A' + 10),
        _ => None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashSet;

    #[test]
    fn encodes_and_decodes_edge_cases() {
        let inputs = [
            "me/scout",
            "a b",
            "..",
            ".",
            "CON",
            "con",
            "NUL",
            "AUX",
            "PRN",
            "COM1",
            "LPT1",
            "a:b",
            "路径/é",
            "",
            "a%2Fb",
            "a/b",
            "../../x",
            "a\\b",
            "a.",
            "a ",
            "\u{0}",
            "A",
            "a",
            "a\u{7f}b",
        ];
        for input in inputs {
            let encoded = encode_name(input);
            assert_eq!(
                decode_name(&encoded).as_deref(),
                Some(input),
                "round trip failed for {input:?}"
            );
            assert!(encoded.starts_with(PREFIX));
            assert!(
                encoded.bytes().skip(1).all(|byte| matches!(
                    byte,
                    b'a'..=b'z' | b'0'..=b'9' | b'_' | b'-' | b'%' | b'A'..=b'F'
                )),
                "unexpected byte in {encoded:?}"
            );
            for forbidden in ['/', '\\', ':', '*', '?', '"', '<', '>', '|', '.', ' '] {
                assert!(
                    !encoded.contains(forbidden),
                    "{encoded:?} contains forbidden character {forbidden:?}"
                );
            }
            let upper = encoded.to_ascii_uppercase();
            assert!(!matches!(
                upper.as_str(),
                "CON" | "PRN" | "AUX" | "NUL" | "COM1" | "LPT1"
            ));
        }
    }

    #[test]
    fn names_are_injective_even_case_insensitively() {
        let inputs = [
            "me/scout",
            "me%2Fscout",
            "A",
            "a",
            "CON",
            "con",
            "x",
            "x%s",
            "é",
            "e\u{301}",
            "",
            ".",
            "..",
            "a/b",
            "a%2Fb",
        ];
        let mut exact = HashSet::new();
        let mut folded = HashSet::new();
        for input in inputs {
            let encoded = encode_name(input);
            assert!(
                exact.insert(encoded.clone()),
                "exact collision for {input:?}: {encoded}"
            );
            assert!(
                folded.insert(encoded.to_ascii_lowercase()),
                "case-insensitive collision for {input:?}: {encoded}"
            );
        }
    }

    #[test]
    fn concrete_encodings() {
        assert_eq!(encode_name("me/scout"), "xme%2Fscout");
        assert_eq!(encode_name("a b"), "xa%20b");
        assert_eq!(encode_name(".."), "x%2E%2E");
        assert_eq!(encode_name("."), "x%2E");
        assert_eq!(encode_name("CON"), "x%43%4F%4E");
        assert_eq!(encode_name("a:b"), "xa%3Ab");
        assert_eq!(encode_name(""), "x");
        assert_eq!(encode_name("../../x"), "x%2E%2E%2F%2E%2E%2Fx");
    }
}
