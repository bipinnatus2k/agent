//! The `agent` command-line interface.
//!
//! This binary is a thin clap front end over the `agent-app` library:
//!
//! * [`agent_app::config`] loads `agent.toml`.
//! * [`agent_app::runtime`] maps it to the Restate runtime configuration and provides the
//!   answer-parsing and entry-formatting helpers.
//! * `serve` opens the archive, builds the runtime dependencies and serves the Restate endpoint;
//!   the other commands talk to the Restate ingress URL configured in `agent.toml`.
//!
//! Missing configuration files fall back to the built-in defaults; a present file with errors
//! prints every problem and exits non-zero.

use std::io::Write;
use std::net::SocketAddr;
use std::path::{Path, PathBuf};
use std::pin::Pin;
use std::sync::Arc;
use std::sync::mpsc::TryRecvError;
use std::time::Duration;

use agent_app::config::Config;
use agent_app::runtime::{
    apply_instructions, format_ask_record, format_entry, parse_answer, runtime_config,
};
use agent_archive::Archive;
use agent_core::AttentionId;
use agent_restate::{
    AsksIngressClient, ConversationIngressClient, Deps, GenaiModelProvider, PageReply, PageRequest,
    StatusReply, StopAck, SubmitAck, SubmitInput,
};
use anyhow::Context;
use clap::{Parser, Subcommand};
use restate_sdk::ingress::{RequestExecutor, ReqwestClient};
use restate_sdk::prelude::{HttpServer, Json};
use std::future::Future;

/// The `agent` command-line interface.
#[derive(Debug, Parser)]
#[command(
    name = "agent",
    version,
    about = "Run the agent runtime and talk to its conversations through Restate"
)]
struct Cli {
    /// Path to the configuration file; a missing file means built-in defaults
    #[arg(long, global = true, default_value = "agent.toml", value_name = "PATH")]
    config: PathBuf,

    /// The command to run
    #[command(subcommand)]
    command: Commands,
}

/// The available commands.
#[derive(Debug, PartialEq, Eq, Subcommand)]
enum Commands {
    /// Start the Restate endpoint that serves the runtime
    Serve {
        /// Address the endpoint listens on
        #[arg(long, default_value = "127.0.0.1:9080", value_name = "ADDR")]
        listen: String,
    },
    /// Send a message to a conversation
    Send {
        /// Conversation key, for example "me"
        conversation: String,
        /// Message words, joined with single spaces
        #[arg(required = true, value_name = "MESSAGE")]
        message: Vec<String>,
        /// Deliver the message as a Steer for the active Run
        #[arg(long)]
        steer: bool,
    },
    /// Send a Steer to a conversation's active Run
    Steer {
        /// Conversation key, for example "me"
        conversation: String,
        /// Message words, joined with single spaces
        #[arg(required = true, value_name = "MESSAGE")]
        message: Vec<String>,
    },
    /// Stop the active Run of a conversation
    Stop {
        /// Conversation key, for example "me"
        conversation: String,
    },
    /// Show the status of a conversation
    Status {
        /// Conversation key, for example "me"
        conversation: String,
    },
    /// Show a conversation's transcript entries
    Events {
        /// Conversation key, for example "me"
        conversation: String,
        /// First sequence number to show, inclusive
        #[arg(long, default_value_t = 0, value_name = "N")]
        from: u64,
        /// Maximum number of entries requested per page
        #[arg(long, default_value_t = 100, value_name = "N")]
        limit: u32,
        /// Keep polling for new entries until Ctrl-C
        #[arg(long)]
        follow: bool,
    },
    /// List the open questions and approvals
    Asks,
    /// Answer an open question or approval
    Answer {
        /// Conversation key that raised the Attention
        conversation: String,
        /// Attention identifier shown by `asks` or `status`
        attention_id: String,
        /// Answer words: allow/deny keywords or free text
        #[arg(required = true, value_name = "ANSWER")]
        answer: Vec<String>,
    },
    /// Talk with a conversation interactively on stdin/stdout
    Chat {
        /// Conversation key
        #[arg(default_value = "me")]
        conversation: String,
    },
    /// Print the version
    Version,
}

#[tokio::main]
async fn main() -> std::process::ExitCode {
    let cli = Cli::parse();
    match run(cli).await {
        Ok(()) => std::process::ExitCode::SUCCESS,
        Err(error) => {
            eprintln!("error: {error:#}");
            std::process::ExitCode::FAILURE
        }
    }
}

/// Dispatches one parsed command.
async fn run(cli: Cli) -> anyhow::Result<()> {
    match cli.command {
        Commands::Version => {
            println!("agent {}", env!("CARGO_PKG_VERSION"));
            Ok(())
        }
        Commands::Serve { listen } => serve(&cli.config, &listen).await,
        Commands::Send {
            conversation,
            message,
            steer,
        } => send_message(&cli.config, conversation, join_words(&message), steer).await,
        Commands::Steer {
            conversation,
            message,
        } => send_message(&cli.config, conversation, join_words(&message), true).await,
        Commands::Stop { conversation } => stop(&cli.config, conversation).await,
        Commands::Status { conversation } => status(&cli.config, conversation).await,
        Commands::Events {
            conversation,
            from,
            limit,
            follow,
        } => events(&cli.config, conversation, from, limit, follow).await,
        Commands::Asks => asks(&cli.config).await,
        Commands::Answer {
            conversation,
            attention_id,
            answer,
        } => answer_attention(&cli.config, conversation, attention_id, &answer).await,
        Commands::Chat { conversation } => chat(&cli.config, conversation).await,
    }
}

/// Loads `agent.toml` from `path`, falling back to the built-in defaults when it is absent.
///
/// A present file with problems prints every problem in the returned error message.
fn load_config(path: &Path) -> anyhow::Result<Config> {
    match std::fs::read_to_string(path) {
        Ok(text) => parse_config(&text, path),
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => parse_config("", path),
        Err(error) => Err(anyhow::anyhow!(
            "could not read {}: {error}",
            path.display()
        )),
    }
}

/// Parses the text of `agent.toml`, turning every configuration problem into one readable
/// multi-line error.
fn parse_config(text: &str, path: &Path) -> anyhow::Result<Config> {
    Config::from_toml(text).map_err(|error| {
        let mut message = format!("{} is not valid:", path.display());
        for problem in error.problems() {
            message.push_str(&format!("\n  {problem}"));
        }
        anyhow::anyhow!(message)
    })
}

/// Joins command-line words with single spaces.
fn join_words(words: &[String]) -> String {
    words.join(" ")
}

/// Initializes tracing with the configured log filter, falling back to `info`.
fn init_tracing(level: Option<&str>) {
    let filter = level.unwrap_or("info");
    let env_filter = tracing_subscriber::EnvFilter::try_new(filter)
        .unwrap_or_else(|_| tracing_subscriber::EnvFilter::new("info"));
    let _ = tracing_subscriber::fmt()
        .with_env_filter(env_filter)
        .try_init();
}

/// Serves the Restate endpoint with the archive, model provider and runtime configuration
/// mapped from `agent.toml`.
async fn serve(config_path: &Path, listen: &str) -> anyhow::Result<()> {
    let cfg = load_config(config_path)?;
    init_tracing(cfg.log_level.as_deref());
    let mut runtime = runtime_config(&cfg)?;
    apply_instructions(&mut runtime, &cfg)?;
    let schedules = runtime.schedules.clone();
    let archive_compress_after = runtime.archive_compress_after;
    let archive_retention = runtime.archive_retention;
    let ingress_url = cfg.restate.url.clone();
    let archive_dir = runtime.archive_dir.clone();
    let archive = Arc::new(
        Archive::open(archive_dir.clone())
            .with_context(|| format!("could not open the archive at {}", archive_dir.display()))?,
    );
    let provider = GenaiModelProvider::from_config(&runtime);
    let deps = Deps::new(runtime, Arc::clone(&archive), Arc::new(provider));
    let endpoint = agent_restate::endpoint(Arc::new(deps));
    tokio::spawn(agent_app::maintenance::run(
        archive,
        archive_compress_after,
        archive_retention,
        agent_app::maintenance::DEFAULT_INTERVAL,
    ));
    if !schedules.is_empty() {
        tokio::spawn(agent_app::scheduler::run(schedules, ingress_url));
    }
    let addr: SocketAddr = listen
        .parse()
        .with_context(|| format!("invalid listen address `{listen}`"))?;
    println!("listening on {addr}");
    HttpServer::new(endpoint).listen_and_serve(addr).await;
    Ok(())
}

/// Connects the Restate ingress client to `restate.url`.
fn connect_ingress(cfg: &Config) -> anyhow::Result<ReqwestClient> {
    let url = cfg.restate.url.as_str();
    let uri = url
        .parse()
        .with_context(|| format!("invalid restate.url `{url}`"))?;
    ReqwestClient::connect(uri).with_context(|| format!("could not connect to Restate at {url}"))
}

/// Builds the ingress client for one Conversation key.
fn conversation_client(
    cfg: &Config,
    conversation: String,
) -> anyhow::Result<ConversationIngressClient<impl RequestExecutor>> {
    let client = connect_ingress(cfg)?;
    Ok(ConversationIngressClient::from_client(client, conversation))
}

/// Delivers one Input through the Conversation's `submit` handler.
async fn submit_input<E>(
    conversation: &ConversationIngressClient<E>,
    input: SubmitInput,
) -> anyhow::Result<SubmitAck>
where
    E: RequestExecutor,
{
    let response = conversation
        .submit(Json(input))
        .call()
        .await
        .context("submit call failed")?;
    let body = response
        .into_body()
        .context("submit reply could not be decoded")?;
    Ok(body.into_inner())
}

/// Calls the Conversation's `stop` handler.
async fn stop_run<E>(conversation: &ConversationIngressClient<E>) -> anyhow::Result<StopAck>
where
    E: RequestExecutor,
{
    let response = conversation
        .stop()
        .call()
        .await
        .context("stop call failed")?;
    let body = response
        .into_body()
        .context("stop reply could not be decoded")?;
    Ok(body.into_inner())
}

/// Calls the Conversation's shared `status` handler.
async fn conversation_status<E>(
    conversation: &ConversationIngressClient<E>,
) -> anyhow::Result<StatusReply>
where
    E: RequestExecutor,
{
    let response = conversation
        .status()
        .call()
        .await
        .context("status call failed")?;
    let body = response
        .into_body()
        .context("status reply could not be decoded")?;
    Ok(body.into_inner())
}

/// Calls the Conversation's shared `entries` handler for one page.
async fn conversation_entries<E>(
    conversation: &ConversationIngressClient<E>,
    from_sequence: u64,
    limit: u32,
) -> anyhow::Result<PageReply>
where
    E: RequestExecutor,
{
    let response = conversation
        .entries(Json(PageRequest {
            from_sequence,
            limit,
        }))
        .call()
        .await
        .context("entries call failed")?;
    let body = response
        .into_body()
        .context("entries reply could not be decoded")?;
    Ok(body.into_inner())
}

/// Formats a [`SubmitAck`] as one line.
fn format_submit_ack(ack: &SubmitAck) -> String {
    format!(
        "accepted={} started={} run_id={}",
        ack.accepted,
        ack.started,
        ack.run_id.as_deref().unwrap_or("-")
    )
}

/// Formats a [`StopAck`] as one line.
fn format_stop_ack(ack: &StopAck) -> String {
    format!(
        "stopped={} run_id={}",
        ack.stopped,
        ack.run_id.as_deref().unwrap_or("-")
    )
}

/// Formats a [`StatusReply`] as its text plus any pending attention.
fn format_status(reply: &StatusReply) -> String {
    let mut out = reply.text.clone();
    if let Some(pending) = &reply.pending_attention {
        out.push_str(&format!(
            "\npending attention {}: {}",
            pending.id, pending.question
        ));
    }
    out
}

/// Sends one message to a Conversation as a Follow-up or a Steer.
async fn send_message(
    config_path: &Path,
    conversation: String,
    text: String,
    steer: bool,
) -> anyhow::Result<()> {
    let cfg = load_config(config_path)?;
    let client = conversation_client(&cfg, conversation)?;
    let ack = submit_input(&client, SubmitInput::Message { text, steer }).await?;
    println!("{}", format_submit_ack(&ack));
    Ok(())
}

/// Stops a Conversation's active Run.
async fn stop(config_path: &Path, conversation: String) -> anyhow::Result<()> {
    let cfg = load_config(config_path)?;
    let client = conversation_client(&cfg, conversation)?;
    let ack = stop_run(&client).await?;
    println!("{}", format_stop_ack(&ack));
    Ok(())
}

/// Prints a Conversation's status.
async fn status(config_path: &Path, conversation: String) -> anyhow::Result<()> {
    let cfg = load_config(config_path)?;
    let client = conversation_client(&cfg, conversation)?;
    let reply = conversation_status(&client).await?;
    println!("{}", format_status(&reply));
    Ok(())
}

/// Prints transcript entries, optionally following the Conversation until Ctrl-C.
async fn events(
    config_path: &Path,
    conversation: String,
    from: u64,
    limit: u32,
    follow: bool,
) -> anyhow::Result<()> {
    let cfg = load_config(config_path)?;
    let client = conversation_client(&cfg, conversation)?;
    let mut ctrl_c = Box::pin(tokio::signal::ctrl_c());

    if !follow {
        let page = tokio::select! {
            result = conversation_entries(&client, from, limit) => result?,
            result = &mut ctrl_c => {
                result.context("could not listen for Ctrl-C")?;
                return Ok(());
            }
        };
        for entry in &page.entries {
            println!("{}", format_entry(entry));
        }
        return Ok(());
    }

    let mut next = from;
    loop {
        // Drain every page that is already available before waiting for more.
        loop {
            let page = tokio::select! {
                result = conversation_entries(&client, next, limit) => result?,
                result = &mut ctrl_c => {
                    result.context("could not listen for Ctrl-C")?;
                    return Ok(());
                }
            };
            let count = page.entries.len();
            for entry in &page.entries {
                println!("{}", format_entry(entry));
            }
            let Some(last) = page.last_sequence else {
                break;
            };
            let advanced = last.saturating_add(1);
            if advanced == next {
                break;
            }
            next = advanced;
            if count == 0 || count < limit as usize {
                break;
            }
        }
        tokio::select! {
            result = &mut ctrl_c => {
                result.context("could not listen for Ctrl-C")?;
                break;
            }
            _ = tokio::time::sleep(Duration::from_millis(500)) => {}
        }
    }
    Ok(())
}

/// Lists the open Attentions in the global `Asks` object.
async fn asks(config_path: &Path) -> anyhow::Result<()> {
    let cfg = load_config(config_path)?;
    let client = connect_ingress(&cfg)?;
    let asks = AsksIngressClient::from_client(client, "global");
    let response = asks.list().call().await.context("asks list call failed")?;
    let body = response
        .into_body()
        .context("asks list reply could not be decoded")?;
    let records = body.into_inner();
    if records.is_empty() {
        println!("No pending questions.");
    } else {
        for record in &records {
            println!("{}", format_ask_record(record));
        }
    }
    Ok(())
}

/// Submits an Answer to an open Attention.
async fn answer_attention(
    config_path: &Path,
    conversation: String,
    attention_id: String,
    words: &[String],
) -> anyhow::Result<()> {
    let cfg = load_config(config_path)?;
    let client = conversation_client(&cfg, conversation)?;
    let attention_id = AttentionId::new(attention_id.clone())
        .with_context(|| format!("invalid attention id `{attention_id}`"))?;
    let value = parse_answer(words);
    let ack = submit_input(
        &client,
        SubmitInput::Answer {
            attention_id,
            value,
        },
    )
    .await?;
    println!("{}", format_submit_ack(&ack));
    Ok(())
}

/// What reading one line from stdin produced.
enum ReadOutcome {
    /// A complete line, including its newline.
    Line(String),
    /// End of input (Ctrl-D).
    Eof,
    /// The user pressed Ctrl-C.
    Interrupted,
}

/// A background line reader over stdin so interactive input can be interrupted cleanly.
struct LineReader {
    receiver: std::sync::mpsc::Receiver<String>,
}

impl LineReader {
    /// Starts a thread that reads stdin line by line and forwards the lines.
    fn spawn() -> Self {
        let (sender, receiver) = std::sync::mpsc::channel();
        std::thread::spawn(move || {
            let stdin = std::io::stdin();
            loop {
                let mut line = String::new();
                match stdin.read_line(&mut line) {
                    Ok(0) | Err(_) => break,
                    Ok(_) => {
                        if sender.send(line).is_err() {
                            break;
                        }
                    }
                }
            }
        });
        Self { receiver }
    }
}

/// Reads the next line from stdin, returning on a line, EOF or Ctrl-C.
async fn next_line<F>(reader: &mut LineReader, ctrl_c: &mut Pin<Box<F>>) -> ReadOutcome
where
    F: Future<Output = std::io::Result<()>>,
{
    loop {
        match reader.receiver.try_recv() {
            Ok(line) => return ReadOutcome::Line(line),
            Err(TryRecvError::Disconnected) => return ReadOutcome::Eof,
            Err(TryRecvError::Empty) => {}
        }
        tokio::select! {
            _ = tokio::time::sleep(Duration::from_millis(25)) => {}
            _ = ctrl_c.as_mut() => return ReadOutcome::Interrupted,
        }
    }
}

/// Finds the sequence number after the Conversation's latest entry, so chat only shows entries
/// that appear after the REPL starts.
async fn next_sequence_after_latest<E>(
    conversation: &ConversationIngressClient<E>,
) -> anyhow::Result<u64>
where
    E: RequestExecutor,
{
    let mut next = 0u64;
    loop {
        let page = conversation_entries(conversation, next, 100).await?;
        let Some(last) = page.last_sequence else {
            return Ok(next);
        };
        let advanced = last.saturating_add(1);
        if advanced == next {
            return Ok(next);
        }
        next = advanced;
        if page.entries.len() < 100 {
            return Ok(next);
        }
    }
}

/// Runs the interactive chat REPL: send a message, print new entries while the Run works,
/// answer questions when asked, and show the prompt again once the Conversation is idle.
async fn chat(config_path: &Path, conversation: String) -> anyhow::Result<()> {
    let cfg = load_config(config_path)?;
    let client = conversation_client(&cfg, conversation)?;
    let mut reader = LineReader::spawn();
    let mut ctrl_c = Box::pin(tokio::signal::ctrl_c());
    let mut next_sequence = next_sequence_after_latest(&client).await?;

    loop {
        print!("> ");
        std::io::stdout()
            .flush()
            .context("could not write to stdout")?;
        let line = match next_line(&mut reader, &mut ctrl_c).await {
            ReadOutcome::Line(line) => line,
            ReadOutcome::Eof | ReadOutcome::Interrupted => {
                println!();
                return Ok(());
            }
        };
        let text = line.trim().to_owned();
        if text.is_empty() {
            continue;
        }

        let ack = tokio::select! {
            result = submit_input(&client, SubmitInput::Message { text, steer: false }) => result?,
            _ = &mut ctrl_c => {
                println!();
                return Ok(());
            }
        };
        println!("{}", format_submit_ack(&ack));

        // Poll until the Run ends or asks a human something.
        loop {
            tokio::select! {
                _ = tokio::time::sleep(Duration::from_millis(350)) => {}
                _ = &mut ctrl_c => {
                    println!();
                    return Ok(());
                }
            }

            // Print every entry that appeared since the last poll.
            loop {
                let page = tokio::select! {
                    result = conversation_entries(&client, next_sequence, 100) => result?,
                    _ = &mut ctrl_c => {
                        println!();
                        return Ok(());
                    }
                };
                for entry in &page.entries {
                    println!("{}", format_entry(entry));
                }
                if let Some(last) = page.last_sequence {
                    next_sequence = last.saturating_add(1);
                }
                if page.entries.len() < 100 {
                    break;
                }
            }

            let status = tokio::select! {
                result = conversation_status(&client) => result?,
                _ = &mut ctrl_c => {
                    println!();
                    return Ok(());
                }
            };

            match status.status.as_str() {
                "idle" => break,
                "waiting_human" => {
                    let Some(pending) = status.pending_attention else {
                        continue;
                    };
                    println!("pending question ({}): {}", pending.id, pending.question);
                    print!("answer> ");
                    std::io::stdout()
                        .flush()
                        .context("could not write to stdout")?;
                    let line = match next_line(&mut reader, &mut ctrl_c).await {
                        ReadOutcome::Line(line) => line,
                        ReadOutcome::Eof | ReadOutcome::Interrupted => {
                            println!();
                            return Ok(());
                        }
                    };
                    let words = line
                        .split_whitespace()
                        .map(str::to_owned)
                        .collect::<Vec<_>>();
                    let value = parse_answer(&words);
                    let ack = tokio::select! {
                        result = submit_input(&client, SubmitInput::Answer { attention_id: pending.id, value }) => result?,
                        _ = &mut ctrl_c => {
                            println!();
                            return Ok(());
                        }
                    };
                    println!("{}", format_submit_ack(&ack));
                }
                _ => {}
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use agent_restate::PendingAttentionInfo;

    #[test]
    fn parses_send_with_message_words() {
        let cli = Cli::try_parse_from(["agent", "send", "me", "hello", "world"]).expect("parse");
        assert_eq!(cli.config, PathBuf::from("agent.toml"));
        assert_eq!(
            cli.command,
            Commands::Send {
                conversation: "me".to_owned(),
                message: vec!["hello".to_owned(), "world".to_owned()],
                steer: false,
            }
        );
    }

    #[test]
    fn parses_send_with_steer_flag() {
        let cli = Cli::try_parse_from(["agent", "send", "me", "--steer", "hi"]).expect("parse");
        assert_eq!(
            cli.command,
            Commands::Send {
                conversation: "me".to_owned(),
                message: vec!["hi".to_owned()],
                steer: true,
            }
        );
    }

    #[test]
    fn parses_steer_stop_status_and_asks() {
        assert_eq!(
            Cli::try_parse_from(["agent", "steer", "me", "change", "course"])
                .expect("parse")
                .command,
            Commands::Steer {
                conversation: "me".to_owned(),
                message: vec!["change".to_owned(), "course".to_owned()],
            }
        );
        assert_eq!(
            Cli::try_parse_from(["agent", "stop", "me"])
                .expect("parse")
                .command,
            Commands::Stop {
                conversation: "me".to_owned(),
            }
        );
        assert_eq!(
            Cli::try_parse_from(["agent", "status", "me"])
                .expect("parse")
                .command,
            Commands::Status {
                conversation: "me".to_owned(),
            }
        );
        assert_eq!(
            Cli::try_parse_from(["agent", "asks"])
                .expect("parse")
                .command,
            Commands::Asks
        );
    }

    #[test]
    fn parses_events_flags_and_defaults() {
        let cli = Cli::try_parse_from([
            "agent", "events", "me", "--from", "5", "--limit", "20", "--follow",
        ])
        .expect("parse");
        assert_eq!(
            cli.command,
            Commands::Events {
                conversation: "me".to_owned(),
                from: 5,
                limit: 20,
                follow: true,
            }
        );

        let cli = Cli::try_parse_from(["agent", "events", "me"]).expect("parse");
        assert_eq!(
            cli.command,
            Commands::Events {
                conversation: "me".to_owned(),
                from: 0,
                limit: 100,
                follow: false,
            }
        );
    }

    #[test]
    fn parses_answer_words() {
        let cli = Cli::try_parse_from(["agent", "answer", "me", "attn-1", "allow"]).expect("parse");
        assert_eq!(
            cli.command,
            Commands::Answer {
                conversation: "me".to_owned(),
                attention_id: "attn-1".to_owned(),
                answer: vec!["allow".to_owned()],
            }
        );
        let cli =
            Cli::try_parse_from(["agent", "answer", "me", "attn-1", "use", "blue"]).expect("parse");
        assert_eq!(
            cli.command,
            Commands::Answer {
                conversation: "me".to_owned(),
                attention_id: "attn-1".to_owned(),
                answer: vec!["use".to_owned(), "blue".to_owned()],
            }
        );
    }

    #[test]
    fn parses_chat_default_and_explicit_conversation() {
        assert_eq!(
            Cli::try_parse_from(["agent", "chat"])
                .expect("parse")
                .command,
            Commands::Chat {
                conversation: "me".to_owned(),
            }
        );
        assert_eq!(
            Cli::try_parse_from(["agent", "chat", "work"])
                .expect("parse")
                .command,
            Commands::Chat {
                conversation: "work".to_owned(),
            }
        );
    }

    #[test]
    fn parses_global_config_and_serve_and_version() {
        let cli = Cli::try_parse_from([
            "agent",
            "--config",
            "custom.toml",
            "serve",
            "--listen",
            "0.0.0.0:9999",
        ])
        .expect("parse");
        assert_eq!(cli.config, PathBuf::from("custom.toml"));
        assert_eq!(
            cli.command,
            Commands::Serve {
                listen: "0.0.0.0:9999".to_owned(),
            }
        );

        let cli = Cli::try_parse_from(["agent", "serve"]).expect("parse");
        assert_eq!(
            cli.command,
            Commands::Serve {
                listen: "127.0.0.1:9080".to_owned(),
            }
        );

        assert_eq!(
            Cli::try_parse_from(["agent", "version"])
                .expect("parse")
                .command,
            Commands::Version
        );

        let cli = Cli::try_parse_from(["agent", "status", "me", "--config", "later.toml"])
            .expect("parse");
        assert_eq!(cli.config, PathBuf::from("later.toml"));
    }

    #[test]
    fn rejects_unknown_commands_and_missing_arguments() {
        assert!(Cli::try_parse_from(["agent", "bogus"]).is_err());
        assert!(Cli::try_parse_from(["agent", "send", "me"]).is_err());
        assert!(Cli::try_parse_from(["agent", "answer", "me", "attn-1"]).is_err());
        assert!(Cli::try_parse_from(["agent"]).is_err());
    }

    #[test]
    fn formats_acks_and_status() {
        assert_eq!(
            format_submit_ack(&SubmitAck {
                accepted: true,
                started: true,
                run_id: Some("r0".to_owned()),
            }),
            "accepted=true started=true run_id=r0"
        );
        assert_eq!(
            format_submit_ack(&SubmitAck {
                accepted: false,
                started: false,
                run_id: None,
            }),
            "accepted=false started=false run_id=-"
        );
        assert_eq!(
            format_stop_ack(&StopAck {
                stopped: true,
                run_id: Some("r0".to_owned()),
            }),
            "stopped=true run_id=r0"
        );
        assert_eq!(
            format_stop_ack(&StopAck {
                stopped: false,
                run_id: None,
            }),
            "stopped=false run_id=-"
        );

        let mut status = StatusReply::default();
        assert_eq!(format_status(&status), "idle");
        status.status = "waiting_human".to_owned();
        status.text = "waiting for a human: Which colour?".to_owned();
        status.pending_attention = Some(PendingAttentionInfo {
            id: AttentionId::new("attn-1").expect("attention id"),
            question: "Which colour?".to_owned(),
        });
        assert_eq!(
            format_status(&status),
            "waiting for a human: Which colour?\npending attention attn-1: Which colour?"
        );
    }

    #[test]
    fn joins_message_words_with_single_spaces() {
        assert_eq!(join_words(&[]), "");
        assert_eq!(
            join_words(&["hello".to_owned(), "world".to_owned()]),
            "hello world"
        );
    }

    #[test]
    fn config_errors_list_every_problem() {
        let error = parse_config("[agents.default]\nmax_steps = 0\n", Path::new("agent.toml"))
            .expect_err("invalid configuration");
        let message = format!("{error:#}");
        assert!(message.contains("agent.toml is not valid:"), "{message}");
        assert!(message.contains("agents.default.max_steps"), "{message}");
    }
}
