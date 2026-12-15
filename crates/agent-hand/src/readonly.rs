//! A conservative check for command lines that only read.
//!
//! The runtime can use this to skip asking a person about a command it is confident cannot
//! change anything. It is a **convenience check, not a security boundary**: it parses a shell
//! command line with a small hand-written scanner, and a shell is free to interpret the same
//! line differently. Never use it to grant a capability a Verdict would otherwise refuse.

/// Programs that only read, and can therefore be the whole of a read-only command line.
///
/// `git` is not here: only [`is_read_only_command_line`]'s explicit `git status` / `git log` /
/// `git diff` forms count, because most `git` subcommands write.
pub const READ_ONLY_COMMANDS: &[&str] = &[
    "cat", "head", "tail", "ls", "pwd", "rg", "grep", "find", "wc", "which", "file", "stat", "du",
    "df", "echo", "printenv", "uname", "whoami",
];

/// `git` subcommands that only read.
const READ_ONLY_GIT_SUBCOMMANDS: &[&str] = &["status", "log", "diff", "show", "describe", "blame"];

/// Options that make an allow-listed program run another program or write a file, or (for `git`)
/// reach outside the repository. An allow-listed program carrying one of these is refused.
///
/// The list is checked against every word of the command, in both `--option` and
/// `--option=value` form. Being on this list is not a claim that the option is dangerous in every
/// program; refusing an extra line is the point.
///
/// This is a deny-list, so it is complete only as far as anyone has thought to extend it. When a
/// new escape is found, add it here together with a test, as `-fprintf` and `--read-functions`
/// were. It is safe to be incomplete only because the check is never a security boundary: see
/// [`is_read_only_command_line`].
const EXECUTION_OPTIONS: &[&str] = &[
    "-exec",
    "-execdir",
    "-ok",
    "-okdir",
    "-delete",
    "-fprint",
    "-fprint0",
    "-fprintf",
    "-fls",
    "--exec",
    "--pre",
    "--pre-glob",
    "--hostname-bin",
    "--output",
    "--read-functions",
    "--upload-pack",
    "--receive-pack",
    "--ext-diff",
    "--textconv",
];

/// Whether a command line consists only of allow-listed read-only commands.
///
/// Pipes between read-only commands are fine. Everything else is refused, including redirection
/// of output to files, command substitution (`$(...)`, backticks, `<(...)`, `>(...)`), background
/// execution, subshells, and `&&` / `||` / `;` / newline chaining. The answer is `false` whenever
/// this scanner is unsure, and an empty command line is not read-only.
///
/// # Limits
///
/// This is a convenience check, **not a security boundary**. It reads the line as a person would,
/// with a small hand-written scanner: quoting is honored well enough to find separators, but not
/// every shell dialect is modeled, and a shell may disagree about what a line means. Use it to
/// avoid asking about `ls`, never to permit something a permission rule would refuse.
///
/// A wrong `true` is possible and has happened: the list of refused options in this file is a
/// deny-list that only grows when someone finds the next escape. The runtime must therefore use
/// the answer for one purpose only: to spare the human a confirmation when the rule for this
/// command is "ask". It must not turn a "deny" into an allow, and it is not what makes "auto"
/// safe.
pub fn is_read_only_command_line(line: &str) -> bool {
    let Some(tokens) = tokenize(line) else {
        // Unbalanced quotes or a construct the scanner does not model.
        return false;
    };
    if tokens.is_empty() {
        return false;
    }

    let mut commands: Vec<Vec<Token>> = vec![Vec::new()];
    for token in tokens {
        match token {
            Token::Operator(operator) if operator.is_pipe() => commands.push(Vec::new()),
            Token::Operator(_) => return false,
            Token::Word(_) => {
                let Some(current) = commands.last_mut() else {
                    return false;
                };
                current.push(token);
            }
        }
    }

    commands.iter().all(|command| is_read_only_command(command))
}

/// A lexical token: a word, or an operator the scanner recognized.
#[derive(Debug, Clone, PartialEq, Eq)]
enum Token {
    Word(String),
    Operator(Operator),
}

/// Shell operators the scanner recognizes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Operator {
    /// `|`
    Pipe,
    /// `>` or `>>` or `>|` or `&>` or `&>>`
    Redirect,
    /// `<`, `<<`, `<<<`
    ReadRedirect,
    /// `&&`, `||`, `;`, `&`, newline
    Chain,
}

impl Operator {
    fn is_pipe(self) -> bool {
        matches!(self, Self::Pipe)
    }
}

/// Splits a command line into words and operators, or `None` if it uses something this scanner
/// does not model.
///
/// Quoted text stays inside its word and never produces operators. `$(`/backticks/`<(`/`>(` are
/// command substitution and are refused outright.
fn tokenize(line: &str) -> Option<Vec<Token>> {
    let bytes = line.as_bytes();
    let mut tokens = Vec::new();
    let mut word = String::new();
    let mut in_word = false;
    let mut index = 0usize;

    // A word is flushed when a separator or operator ends it.
    let flush = |word: &mut String, in_word: &mut bool, tokens: &mut Vec<Token>| {
        if *in_word {
            tokens.push(Token::Word(std::mem::take(word)));
            *in_word = false;
        }
    };

    while index < bytes.len() {
        let byte = bytes[index];
        match byte {
            b'\\' => {
                // Escaped character: part of the current word, always literal.
                let next = bytes.get(index + 1)?;
                word.push(*next as char);
                in_word = true;
                index += 2;
            }
            b'\'' => {
                let rest = &line[index + 1..];
                let end = rest.find('\'')?;
                word.push_str(&rest[..end]);
                in_word = true;
                index += end + 2;
            }
            b'"' => {
                // Double quotes allow `\"` and `\\` escapes but nothing else; substitution is
                // refused even inside them, because a shell would perform it.
                let mut cursor = index + 1;
                let mut closed = false;
                while cursor < bytes.len() {
                    match bytes[cursor] {
                        b'\\' => {
                            let next = *bytes.get(cursor + 1)?;
                            match next {
                                b'"' | b'\\' | b'$' | b'`' => {
                                    word.push(next as char);
                                    cursor += 2;
                                }
                                b'\n' => cursor += 2,
                                _ => {
                                    word.push('\\');
                                    cursor += 1;
                                }
                            }
                        }
                        b'"' => {
                            closed = true;
                            cursor += 1;
                            break;
                        }
                        b'$' | b'`' => return None,
                        _ => {
                            // Copy one character, keeping multibyte sequences intact.
                            let start = cursor;
                            cursor += 1;
                            while cursor < bytes.len() && (bytes[cursor] & 0xC0) == 0x80 {
                                cursor += 1;
                            }
                            word.push_str(&line[start..cursor]);
                        }
                    }
                }
                if !closed {
                    return None;
                }
                in_word = true;
                index = cursor;
            }
            b'$' | b'`' => return None,
            b'(' | b')' => return None,
            b'\n' | b';' => {
                flush(&mut word, &mut in_word, &mut tokens);
                tokens.push(Token::Operator(Operator::Chain));
                index += 1;
            }
            b'&' => {
                flush(&mut word, &mut in_word, &mut tokens);
                // `&&`, `&>`, `&>>` are operators; a bare `&` is a chain.
                match bytes.get(index + 1) {
                    Some(b'&') => {
                        tokens.push(Token::Operator(Operator::Chain));
                        index += 2;
                    }
                    Some(b'>') => {
                        tokens.push(Token::Operator(Operator::Redirect));
                        index += 2;
                        if bytes.get(index) == Some(&b'>') {
                            index += 1;
                        }
                    }
                    _ => return None,
                }
            }
            b'|' => {
                flush(&mut word, &mut in_word, &mut tokens);
                match bytes.get(index + 1) {
                    Some(b'|') => {
                        tokens.push(Token::Operator(Operator::Chain));
                        index += 2;
                    }
                    Some(b'&') => {
                        // `|&` merges stderr into the pipe; treat it as a pipe, which is safe
                        // only if both sides are read-only, and the command check enforces that.
                        tokens.push(Token::Operator(Operator::Pipe));
                        index += 2;
                    }
                    _ => {
                        tokens.push(Token::Operator(Operator::Pipe));
                        index += 1;
                    }
                }
            }
            b'>' => {
                flush(&mut word, &mut in_word, &mut tokens);
                tokens.push(Token::Operator(Operator::Redirect));
                index += 1;
                if bytes.get(index) == Some(&b'>') {
                    index += 1;
                }
                if bytes.get(index) == Some(&b'|') {
                    index += 1;
                }
            }
            b'<' => {
                flush(&mut word, &mut in_word, &mut tokens);
                tokens.push(Token::Operator(Operator::ReadRedirect));
                index += 1;
                while bytes.get(index) == Some(&b'<') {
                    index += 1;
                }
            }
            b' ' | b'\t' | b'\r' => {
                flush(&mut word, &mut in_word, &mut tokens);
                index += 1;
            }
            b'#' => {
                // A comment starts only at a word boundary; inside a word it is literal.
                if in_word {
                    word.push('#');
                    index += 1;
                } else {
                    break;
                }
            }
            _ => {
                let start = index;
                index += 1;
                while index < bytes.len() {
                    let next = bytes[index];
                    let boundary = matches!(
                        next,
                        b' ' | b'\t'
                            | b'\r'
                            | b'\n'
                            | b';'
                            | b'&'
                            | b'|'
                            | b'<'
                            | b'>'
                            | b'\''
                            | b'"'
                            | b'\\'
                            | b'$'
                            | b'`'
                            | b'('
                            | b')'
                    );
                    if boundary {
                        break;
                    }
                    index += 1;
                }
                word.push_str(&line[start..index]);
                in_word = true;
            }
        }
    }

    flush(&mut word, &mut in_word, &mut tokens);
    Some(tokens)
}

/// Whether one simple command (no operators) is read-only.
fn is_read_only_command(tokens: &[Token]) -> bool {
    let mut words = tokens.iter().filter_map(|token| match token {
        Token::Word(word) => Some(word.as_str()),
        Token::Operator(_) => None,
    });

    let Some(program) = words.next() else {
        return false;
    };
    if program.is_empty() {
        return false;
    }
    let rest: Vec<&str> = words.collect();

    if program.starts_with('-') || program.contains('=') {
        // An option in command position, or an assignment prefix such as `FOO=bar ls`: not a
        // plain command invocation.
        return false;
    }

    let base = command_base_name(program);
    if !is_allow_listed(base, program) {
        return false;
    }

    // Any word naming an execution or write option refuses the command, even as an argument:
    // `find . -exec rm {} +` and `rg --pre cat x` are the usual escapes.
    if std::iter::once(program)
        .chain(rest.iter().copied())
        .any(is_execution_option)
    {
        return false;
    }

    if base == "git" {
        let Some(subcommand) = rest.first().copied() else {
            return false;
        };
        if !READ_ONLY_GIT_SUBCOMMANDS.contains(&subcommand) {
            return false;
        }
        // Options that run a program or write outside the object database.
        if rest
            .iter()
            .any(|word| matches!(*word, "-c" | "--git-dir" | "--work-tree" | "--namespace"))
        {
            return false;
        }
    }

    true
}

/// The program name without a directory or a Windows executable extension.
fn command_base_name(program: &str) -> &str {
    let base = program.rsplit(['/', '\\']).next().unwrap_or(program);
    base.strip_suffix(".exe").unwrap_or(base)
}

/// Whether a command is on the allow-list, either bare or as a path inside its own tree.
///
/// A qualified path is accepted only when it has no `..` component, so `./bin/ls` is fine and
/// `../../bin/ls` is not.
fn is_allow_listed(base: &str, program: &str) -> bool {
    if READ_ONLY_COMMANDS.contains(&base) || base == "git" {
        return !program.contains("..");
    }
    false
}

/// Whether a word names an option that runs a program or writes outside the repository.
fn is_execution_option(word: &str) -> bool {
    let name = word.split('=').next().unwrap_or(word);
    EXECUTION_OPTIONS.contains(&name)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn allows_simple_reads() {
        for line in [
            "ls",
            "ls -la /tmp",
            "pwd",
            "cat Cargo.toml",
            "head -n 5 readme.md",
            "tail -f log.txt",
            "rg --version",
            "grep -rn needle .",
            "find . -name '*.rs'",
            "wc -l src/lib.rs",
            "which bash",
            "git status",
            "git log --oneline -5",
            "git diff HEAD~1",
            "git show HEAD:README.md",
            "  ls  ",
            "ls | wc -l",
            "cat file | head -n 1 | wc -l",
            "git log | grep fix",
        ] {
            assert!(
                is_read_only_command_line(line),
                "expected read-only: {line}"
            );
        }
    }

    #[test]
    fn refuses_redirection_to_files() {
        for line in [
            "ls > files.txt",
            "ls >> files.txt",
            "cat file > copy",
            "ls 2> errors.txt",
            "ls &> all.txt",
            "ls >| forced.txt",
            "cat < input",
            "cat <<< 'here'",
            "ls 2>&1 > out",
        ] {
            assert!(
                !is_read_only_command_line(line),
                "expected not read-only: {line}"
            );
        }
    }

    #[test]
    fn refuses_tee() {
        for line in ["ls | tee out.txt", "ls | tee", "cat a | tee -a b"] {
            assert!(
                !is_read_only_command_line(line),
                "expected not read-only: {line}"
            );
        }
    }

    #[test]
    fn refuses_chaining_into_writes() {
        for line in [
            "ls && rm -rf build",
            "ls; rm -rf build",
            "ls || touch marker",
            "ls & rm -rf build",
            "ls\nrm -rf build",
            "pwd && cargo build",
            "cat a; cat b > c",
        ] {
            assert!(
                !is_read_only_command_line(line),
                "expected not read-only: {line}"
            );
        }
    }

    #[test]
    fn refuses_command_substitution() {
        for line in [
            "cat $(ls)",
            "cat `ls`",
            "ls $(rm -rf build)",
            "echo \"$(id)\"",
            "ls <(cat secret)",
            "ls >(cat)",
            "diff <(ls a) <(ls b)",
        ] {
            assert!(
                !is_read_only_command_line(line),
                "expected not read-only: {line}"
            );
        }
    }

    #[test]
    fn refuses_writes_and_unknowns() {
        for line in [
            "",
            "   ",
            "rm -rf build",
            "touch file",
            "mv a b",
            "echo hi > file",
            "unknown-command --flag",
            "git push",
            "git commit -m x",
            "git -c core.pager=sh log",
            "find . -exec rm {} ;",
            "find . -delete",
            "rg --pre cat pattern",
            "(ls)",
            "ls > /dev/null",
            "FOO=bar ls",
            "-ls",
            "git status --output=out.txt",
            "sh -c ls",
            "ls | sh",
        ] {
            assert!(
                !is_read_only_command_line(line),
                "expected not read-only: {line}"
            );
        }
    }

    #[test]
    fn execution_options_refuse_the_command() {
        for line in [
            "find . -exec rm {} +",
            "find . -execdir rm {} +",
            "find . -ok rm {} ;",
            "find . -fprint list",
            "find . -fprintf list '%p'",
            "rg --pre cat x",
            "rg --hostname-bin=sh x",
            "git log --output=log.txt",
            // GNU `which --read-functions` prints shell code it has read; piped on, it runs.
            "which --read-functions",
            "which --read-functions | sh",
        ] {
            assert!(
                !is_read_only_command_line(line),
                "expected not read-only: {line}"
            );
        }
    }

    #[test]
    fn refuses_unbalanced_quotes() {
        assert!(!is_read_only_command_line("cat 'unclosed"));
        assert!(!is_read_only_command_line("cat \"unclosed"));
    }

    #[test]
    fn quoting_hides_operators() {
        // The `>` is inside quotes, so it is an ordinary character of the word.
        assert!(is_read_only_command_line("grep 'a > b' file.txt"));
        assert!(is_read_only_command_line("rg \"x > y\" src"));
        // But a real operator after a quoted word still counts.
        assert!(!is_read_only_command_line("grep 'a' file.txt > out.txt"));
        // Quoted shell names are still forbidden programs.
        assert!(!is_read_only_command_line("'sh' -c 'rm -rf build'"));
    }

    #[test]
    fn path_qualified_allow_listed_commands_are_fine() {
        assert!(is_read_only_command_line("/bin/ls -l"));
        assert!(is_read_only_command_line("./bin/cat file"));
        assert!(is_read_only_command_line("/usr/bin/git status"));
        assert!(!is_read_only_command_line("/bin/sh -c 'rm -rf build'"));
        assert!(!is_read_only_command_line("../bin/ls"));
        assert!(!is_read_only_command_line("./unknown-tool --flag"));
    }

    #[test]
    fn comments_are_not_commands() {
        assert!(is_read_only_command_line("ls # list files"));
        // A `#` inside a word is literal and part of an argument, not a new command.
        assert!(is_read_only_command_line("cat file#1"));
    }

    #[test]
    fn pipe_into_forbidden_program_is_refused() {
        assert!(!is_read_only_command_line("cat file | sh"));
        assert!(!is_read_only_command_line("cat file | xargs rm"));
        assert!(!is_read_only_command_line("ls | python3 -"));
    }

    #[test]
    fn tokenize_separates_operators() {
        let tokens = tokenize("ls | grep x").unwrap();
        assert_eq!(
            tokens,
            vec![
                Token::Word("ls".into()),
                Token::Operator(Operator::Pipe),
                Token::Word("grep".into()),
                Token::Word("x".into()),
            ]
        );
    }
}
