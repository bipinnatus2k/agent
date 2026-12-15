//! The read-only command check, exercised through the public API.

use agent_hand::{READ_ONLY_COMMANDS, is_read_only_command_line};

#[test]
fn plain_reads_pass() {
    for line in [
        "ls",
        "ls -la",
        "cat README.md",
        "head -n 20 src/lib.rs",
        "tail -n 5 log.txt",
        "rg TODO src",
        "grep -n error build.log",
        "find . -type f",
        "find . -name '*.rs'",
        "pwd",
        "which cargo",
        "wc -l src/lib.rs",
        "git status",
        "git log --oneline",
        "git diff",
        "git diff --stat HEAD~1",
    ] {
        assert!(
            is_read_only_command_line(line),
            "expected read-only: {line}"
        );
    }
}

#[test]
fn pipes_between_reads_pass() {
    for line in [
        "cat src/lib.rs | head -n 10",
        "ls -la | grep 'lib.rs'",
        "rg fn src | head -n 3",
        "cat a b | grep x | tail -n 1",
        "git log --oneline | head -n 5",
    ] {
        assert!(
            is_read_only_command_line(line),
            "expected read-only: {line}"
        );
    }
}

#[test]
fn redirection_fails() {
    for line in [
        "ls > files.txt",
        "ls >> files.txt",
        "cat a | tee b",
        "ls 2> err.txt",
        "ls &> all.txt",
        "cat < input.txt",
        "cat <<< here-string",
        "echo hi >| forced.txt",
    ] {
        assert!(
            !is_read_only_command_line(line),
            "expected not read-only: {line}"
        );
    }
}

#[test]
fn chaining_fails() {
    for line in [
        "ls; rm -rf target",
        "ls && cargo build",
        "ls || touch marker",
        "pwd & rm -rf target",
        "ls\nrm -rf target",
        "cat a; cat b > c",
    ] {
        assert!(
            !is_read_only_command_line(line),
            "expected not read-only: {line}"
        );
    }
}

#[test]
fn substitution_fails() {
    for line in [
        "cat $(ls)",
        "cat `ls`",
        "rg $(rm -rf target)",
        "diff <(ls a) <(ls b)",
        "cat >(tee out)",
        "echo \"$(id)\"",
    ] {
        assert!(
            !is_read_only_command_line(line),
            "expected not read-only: {line}"
        );
    }
}

#[test]
fn non_read_only_programs_fail() {
    for line in [
        "rm -rf target",
        "cp a b",
        "mv a b",
        "touch file",
        "mkdir dir",
        "cargo build",
        "git push",
        "git commit -m x",
        "npm install",
        "python script.py",
        "sh -c 'ls'",
        "sudo ls",
        "xargs rm",
        "./script.sh",
        "/bin/sh",
    ] {
        assert!(
            !is_read_only_command_line(line),
            "expected not read-only: {line}"
        );
    }
}

#[test]
fn executable_options_fail() {
    for line in [
        "find . -exec rm {} +",
        "find . -execdir rm {} +",
        "find . -delete",
        "find . -fprint list.txt",
        "rg --pre cat needle",
        "git log --output=log.txt",
    ] {
        assert!(
            !is_read_only_command_line(line),
            "expected not read-only: {line}"
        );
    }
}

#[test]
fn empty_input_fails() {
    assert!(!is_read_only_command_line(""));
    assert!(!is_read_only_command_line("   "));
    assert!(!is_read_only_command_line("\n"));
}

#[test]
fn quotes_are_respected() {
    assert!(is_read_only_command_line("grep 'a > b' file.txt"));
    assert!(is_read_only_command_line("rg \"one | two\" src"));
    assert!(!is_read_only_command_line("grep 'a' file.txt > out.txt"));
    assert!(!is_read_only_command_line("cat 'unclosed"));
    assert!(!is_read_only_command_line("cat \"unclosed"));
}

#[test]
fn the_allow_list_is_documented_and_does_not_include_writers() {
    for writer in ["rm", "mv", "cp", "touch", "tee", "git", "sh", "bash"] {
        assert!(
            !READ_ONLY_COMMANDS.contains(&writer),
            "`{writer}` must not be on the read-only allow-list"
        );
    }
    for reader in [
        "ls", "cat", "head", "tail", "rg", "grep", "find", "pwd", "which",
    ] {
        assert!(
            READ_ONLY_COMMANDS.contains(&reader),
            "`{reader}` should be on the read-only allow-list"
        );
    }
}

/// The checker is documented as a convenience, not a boundary; this pins the conservative
/// default for a line no scanner can be sure about.
#[test]
fn unsure_inputs_answer_false() {
    for line in [
        "ls > /dev/null",
        "FOO=bar ls",
        "-ls",
        "ls --",
        "command ls",
        "builtin ls",
    ] {
        // `ls --` and `command ls` are not decoded specially; the answer must be conservative.
        let answer = is_read_only_command_line(line);
        if line == "ls --" {
            // A bare `--` is a plain argument, so this one is allowed.
            assert!(answer, "`ls --` is a plain read");
        } else {
            assert!(!answer, "expected not read-only: {line}");
        }
    }
}
