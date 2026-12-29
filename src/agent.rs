//! Turning a room message into an agent reply.
//!
//! Every room has a folder `rooms/<room id>/` holding:
//! - `SYSTEM.md`: the system prompt (a default is written on first use);
//! - `room.toml`: optional profile: where the agent runs, which tools and
//!   settings it gets, who may be in the room, whether it keeps a session.
//!   Without it a room is locked down: no tools, no settings, no memory.
//! - `session`: the harness session ID for the room's main timeline, when
//!   the profile says `resume`; `threads/<root event id>.session` for each
//!   Matrix thread. A thread is its own conversation, so unrelated topics
//!   don't share one context. The file holds the ID, then on a second
//!   line how many messages the session has had. `!new` clears the
//!   session it is sent in and says how many messages it had.
//!   With `threads`, every main-timeline message starts a new thread.
//!
//! - `context`: the context mode `!context` set, overriding room.toml;
//!   `MEMORY.md`: the room's notes in `digest` mode (see `memory.rs`);
//!   `summaries/`: day and week summaries in `layered` mode (`layered.rs`),
//!   unless room.toml puts them elsewhere (`summaries`, e.g. in the vault).
//! - `transcript.jsonl`: every text message in the room and every reply,
//!   one JSON object per line (`ts`, `sender`, `thread`, `body`). Not sent
//!   to the model as a whole; `window` and `digest` modes quote its end, and
//!   an agent with file tools can read or grep it to look back.
//!
//! Each message (prefixed with the sender's name) is one user turn. The
//! model and harness sit behind [`Harness`]; Claude Code is the first
//! implementation, Pi can be a second.

use std::{
    collections::HashMap,
    os::unix::fs::{DirBuilderExt, PermissionsExt},
    path::{Path, PathBuf},
    process::Stdio,
    sync::Arc,
    time::Duration,
};

use anyhow::{Context, Result, bail};
use matrix_sdk::ruma::{OwnedRoomId, OwnedUserId, RoomId};
use serde::Deserialize;
use tokio::{process::Command, sync::Mutex};

use crate::{
    breaker::{Breaker, State},
    layered,
    memory::{self, Mode},
};

const DEFAULT_SYSTEM_PROMPT: &str = "\
You are the agent in a private Matrix chat on Kas's home lab. People write to \
you from their phones and laptops. Each message starts with the sender's name \
in brackets, for example `[Kas] …`.

You only see the latest message, not the earlier conversation. You have no \
tools and no access to files, the lab or anyone's data; say so plainly when a \
question needs them.

Answer briefly, in the language of the message. Your answer is posted to the \
room as Markdown.
";

/// A room's `room.toml`. Every field is optional; the defaults are the
/// locked-down room.
#[derive(Debug, Clone, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct Profile {
    /// Where the agent runs. Default: the room's own folder.
    pub workdir: Option<PathBuf>,
    /// Built-in tools: "" for none, "default" for all, or a list like "Read,Grep".
    pub tools: String,
    /// Claude Code setting sources to load: "user", "project", "local".
    /// With "project", a repo's CLAUDE.md and .claude/ apply.
    pub settings: Vec<String>,
    /// Load the user's MCP servers too.
    pub mcp: bool,
    /// For example "bypassPermissions": tool calls run without asking.
    pub permission_mode: Option<String>,
    /// If set, the agent only runs while every member of the room is listed.
    pub members: Option<Vec<OwnedUserId>>,
    /// Keep one session per room, so the agent remembers the conversation.
    /// Shorthand for `context = "session"`.
    pub resume: bool,
    /// What a turn remembers of earlier ones (see `memory.rs`). Default:
    /// `session` with `resume`, else `fresh`. `!context` overrides it.
    pub context: Option<Mode>,
    /// Answer a main-timeline message in a new thread started from it, so
    /// every topic gets its own thread and session.
    pub threads: bool,
    /// Whether SYSTEM.md replaces the harness's own system prompt or is
    /// appended to it.
    pub prompt: PromptMode,
    pub model: Option<String>,
    pub timeout_secs: u64,
    /// A readable name for the room, used in the names of its summary
    /// notes (`parley 2026-10-25.md`) and their tags.
    pub name: Option<String>,
    /// Folder for the `layered` mode's summary notes. Default: the room's
    /// `summaries/`. Kas's vault: `…/life/ai/rooms/<name>`.
    pub summaries: Option<PathBuf>,
    /// How the agent speaks: `text` posts the run's final answer; `tool`
    /// gives it a `post` tool instead (see `post.rs`).
    pub reply: ReplyMode,
    /// Other rooms (or parts of them) the `read` and `post` tools may use,
    /// as `[[access]]` tables (see `access.rs`). The room itself is always open.
    pub access: Vec<crate::access::Grant>,
    /// What starts a run: every message (`message`, the default), only
    /// schedules (`schedule`; messages are recorded, and commands work), or
    /// only a message that mentions the bot (`mention`: a Matrix mention of
    /// it, one of `names` as a word, or any message in a thread it already
    /// spoke in). Schedules start runs in every mode.
    pub trigger: Trigger,
    /// Names the bot answers to in a `trigger = "mention"` room, matched as
    /// whole words in any case, e.g. `["melchior"]`.
    pub names: Vec<String>,
    /// How many generations of schedules may make schedules (see
    /// `schedule::Job::depth`). Default 10.
    pub max_depth: u32,
    /// What to do with voice messages: `reply` (transcribe and show the
    /// transcript, the default), `quiet` (transcribe only) or `off`.
    pub voice: crate::voice::Voice,
    /// Base URL of a session viewer (agentsview), e.g.
    /// `https://agents.lab.artintel.ai`. With it, every run keeps its
    /// Claude Code session file, and its first post here links to
    /// `<trace>/sessions/<session id>`, so a run can be followed live.
    pub trace: Option<String>,
    /// Base URL of the call page (`call/`), e.g.
    /// `https://call.lab.artintel.ai`. With it (and `name`), a turn's first
    /// post here links to `<call>/#<name>`, which opens the page on this
    /// agent. The room must be in `clients/call.toml` too.
    pub call: Option<String>,
    /// Run the harness as this Linux user, through sudo and its wrapper,
    /// with a cleared environment (see `confine.rs`). Fails closed.
    pub run_as: Option<String>,
    /// The bot's name in this room only (its `m.room.member` event). The
    /// account's global profile stays as it is.
    pub display_name: Option<String>,
    /// Where a turn runs: `local`, or `agent-platform` for one Kubernetes
    /// Job per turn (see `platform.rs`). Fails closed.
    pub runtime: Runtime,
    /// With `runtime = "agent-platform"`: the platform's profile for the
    /// pod. Default: the platform's default profile.
    pub pod_profile: Option<String>,
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum Runtime {
    #[default]
    Local,
    AgentPlatform,
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Trigger {
    #[default]
    Message,
    Schedule,
    Mention,
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum ReplyMode {
    #[default]
    Text,
    Tool,
}

/// Whether `body` holds one of `names` as a whole word, in any case.
fn names_in(body: &str, names: &[String]) -> bool {
    let words: Vec<String> = body
        .split(|c: char| !c.is_alphanumeric())
        .filter(|w| !w.is_empty())
        .map(str::to_lowercase)
        .collect();
    names.iter().any(|n| words.contains(&n.to_lowercase()))
}

/// Whether the bot (`sender` "agent") has a line in `thread` of the
/// transcript at `path`.
async fn spoke_in(path: &Path, thread: &str) -> bool {
    let Ok(text) = tokio::fs::read_to_string(path).await else {
        return false;
    };
    text.lines()
        .filter_map(|l| serde_json::from_str::<serde_json::Value>(l).ok())
        .any(|v| v["sender"] == "agent" && v["thread"] == thread)
}

impl Default for Profile {
    fn default() -> Self {
        Self {
            workdir: None,
            tools: String::new(),
            settings: Vec::new(),
            mcp: false,
            permission_mode: None,
            members: None,
            resume: false,
            context: None,
            threads: false,
            prompt: PromptMode::Replace,
            model: None,
            timeout_secs: 300,
            name: None,
            summaries: None,
            reply: ReplyMode::Text,
            access: Vec::new(),
            trigger: Trigger::Message,
            names: Vec::new(),
            max_depth: 10,
            voice: crate::voice::Voice::Reply,
            trace: None,
            call: None,
            run_as: None,
            display_name: None,
            runtime: Runtime::Local,
            pod_profile: None,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum PromptMode {
    Replace,
    Append,
}

/// One agent run.
pub struct Run<'a> {
    pub profile: &'a Profile,
    pub system_prompt: &'a str,
    pub workdir: &'a Path,
    pub input: &'a str,
    /// Session to continue, if any.
    pub session: Option<&'a str>,
    /// ID for a new session (without `session`), so it is known before
    /// the run starts.
    pub new_session: Option<&'a str>,
    /// Whether the harness should keep the session for a later turn.
    pub persist: bool,
    /// Extra MCP servers for this run (`--mcp-config` JSON), e.g. parley's
    /// `post` tool.
    pub mcp_config: Option<&'a str>,
}

pub struct Output {
    pub text: String,
    /// Session ID to continue next time, if the harness keeps sessions.
    pub session: Option<String>,
}

/// A session file: the harness session ID and how many messages it has had.
#[derive(Debug, Default, PartialEq)]
pub struct Saved {
    pub id: String,
    /// `None` for files written before parley counted messages.
    pub messages: Option<u64>,
}

impl Saved {
    async fn read(file: &Path) -> Option<Self> {
        let text = tokio::fs::read_to_string(file).await.ok()?;
        let mut lines = text.lines();
        let id = lines.next()?.trim().to_owned();
        if id.is_empty() {
            return None;
        }
        let messages = lines.next().and_then(|l| l.trim().parse().ok());
        Some(Self { id, messages })
    }
}

impl std::fmt::Display for Saved {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        writeln!(f, "{}", self.id)?;
        if let Some(n) = self.messages {
            writeln!(f, "{n}")?;
        }
        Ok(())
    }
}

pub trait Harness: Send + Sync {
    fn run(&self, run: &Run<'_>) -> impl Future<Output = Result<Output>> + Send;
}

/// Claude Code in headless mode, on the logged-in subscription. It never
/// asks questions: whatever the profile does not allow is refused.
pub struct ClaudeCode {
    pub program: String,
    /// The sudo that starts a `run_as` room's runs.
    pub sudo: String,
    /// The folder with each `run_as` user's own folder, `parley-<user>`.
    pub run_dirs: PathBuf,
    /// Where a run's [`Files`] go; only parley's user may enter it.
    pub files: PathBuf,
    /// Where each run gets a cgroup with memory limits (cgroup.rs); `None`
    /// when parley's cgroup is not delegated to it.
    pub cgroups: Option<Arc<crate::cgroup::Pool>>,
    /// At most this many runs at once, over all rooms; the rest wait.
    pub slots: Arc<tokio::sync::Semaphore>,
    /// Where `runtime = "agent-platform"` rooms run.
    pub platform: crate::platform::Platform,
}

impl ClaudeCode {
    pub fn new(program: String) -> Self {
        Self {
            program,
            sudo: crate::confine::SUDO.to_owned(),
            run_dirs: crate::confine::RUN_DIRS.into(),
            files: std::env::temp_dir(),
            cgroups: None,
            slots: Arc::new(tokio::sync::Semaphore::new(
                tokio::sync::Semaphore::MAX_PERMITS,
            )),
            platform: Default::default(),
        }
    }

    /// The command line. Every account on the machine can read it (and sudo
    /// logs it), so it holds no text of the room and no token: the input
    /// goes over stdin, the rest is in `files`.
    fn args(run: &Run<'_>, files: &Files) -> Vec<String> {
        let p = run.profile;
        let mut args: Vec<String> = vec!["-p".into()];
        args.push(match p.prompt {
            PromptMode::Replace => "--system-prompt-file".into(),
            PromptMode::Append => "--append-system-prompt-file".into(),
        });
        args.push(files.prompt.path().display().to_string());
        args.extend(["--tools".into(), p.tools.clone()]);
        if !p.mcp {
            args.push("--strict-mcp-config".into());
        }
        let mcp_config = match &files.mcp_config {
            Some(file) => Some(file.path().display().to_string()),
            // A `run_as` run's config is a path already (confine.rs).
            None => run.mcp_config.map(Into::into),
        };
        if let Some(config) = mcp_config {
            args.extend(["--mcp-config".into(), config]);
            args.extend(["--allowedTools".into(), "mcp__parley__post".into()]);
            // `AskUserQuestion` goes to parley, which asks with a poll
            // (ask.rs); the model does not see the tool itself.
            args.extend([
                "--permission-prompt-tool".into(),
                "mcp__parley__approve".into(),
                "--disallowedTools".into(),
                "mcp__parley__approve".into(),
            ]);
        }
        args.extend(["--setting-sources".into(), p.settings.join(",")]);
        if p.settings.is_empty() {
            args.push("--disable-slash-commands".into());
        }
        if !run.persist {
            args.push("--no-session-persistence".into());
        }
        if let Some(mode) = &p.permission_mode {
            args.extend(["--permission-mode".into(), mode.clone()]);
        }
        if let Some(model) = &p.model {
            args.extend(["--model".into(), model.clone()]);
        }
        if let Some(session) = run.session {
            args.extend(["--resume".into(), session.into()]);
        } else if let Some(id) = run.new_session {
            args.extend(["--session-id".into(), id.into()]);
        }
        args.extend(["--output-format".into(), "json".into()]);
        args
    }
}

/// What a run is given in files instead of on its command line. Dropping it
/// removes them.
struct Files {
    prompt: tempfile::NamedTempFile,
    mcp_config: Option<tempfile::NamedTempFile>,
}

impl Files {
    fn create(cc: &ClaudeCode, run: &Run<'_>) -> Result<Self> {
        let (dir, mode) = match run.profile.run_as.as_deref() {
            // The folder is setgid: its user reads the file as the group.
            Some(user) => (crate::confine::run_dir(&cc.run_dirs, user)?, 0o640),
            None => (cc.files.clone(), 0o600),
        };
        let write = |name: &str, text: &str| {
            use std::io::Write;
            tempfile::Builder::new()
                .prefix(name)
                .permissions(std::fs::Permissions::from_mode(mode))
                .tempfile_in(&dir)
                .and_then(|mut f| f.write_all(text.as_bytes()).map(|()| f))
                .with_context(|| format!("could not write the run's files in {}", dir.display()))
        };
        Ok(Self {
            prompt: write("prompt-", run.system_prompt)?,
            mcp_config: match run.mcp_config {
                Some(config) if run.profile.run_as.is_none() => Some(write("mcp-", config)?),
                _ => None,
            },
        })
    }
}

/// Make the folder for runs' [`Files`], for parley's user only, and empty it:
/// a parley that was killed could not remove its own.
pub fn files_dir(dir: PathBuf) -> Result<PathBuf> {
    let make = || {
        match std::fs::remove_dir_all(&dir) {
            Err(e) if e.kind() != std::io::ErrorKind::NotFound => return Err(e),
            _ => {}
        }
        std::fs::DirBuilder::new().mode(0o700).create(&dir)
    };
    make().with_context(|| format!("could not make {}", dir.display()))?;
    Ok(dir)
}

impl Harness for ClaudeCode {
    async fn run(&self, run: &Run<'_>) -> Result<Output> {
        let timeout = Duration::from_secs(run.profile.timeout_secs);
        let _slot = match self.slots.clone().try_acquire_owned() {
            Ok(slot) => slot,
            Err(_) => {
                eprintln!("run in {} waits for a free slot", run.workdir.display());
                self.slots.clone().acquire_owned().await?
            }
        };
        // Before anything local is set up: it never falls back to a local run.
        if run.profile.runtime == Runtime::AgentPlatform {
            return self.platform.run(run).await;
        }
        let scope = match &self.cgroups {
            Some(pool) => match pool.scope() {
                Ok(scope) => Some(scope),
                Err(e) => {
                    eprintln!("run without its own cgroup: {e:#}");
                    None
                }
            },
            None => None,
        };
        let run_as = run.profile.run_as.as_deref();
        let mut command = match run_as {
            Some(user) => {
                crate::confine::check_user(user)?;
                // Its limits must hold, and only the cgroup can stop a
                // process that runs under root's sudo.
                if scope.is_none() {
                    bail!("not running as {user}: this run has no cgroup of its own");
                }
                let mut c = Command::new(&self.sudo);
                c.args(["-n", "-u", user])
                    .arg(crate::confine::wrapper(user))
                    .env_clear()
                    // The wrapper picks the working directory.
                    .current_dir("/");
                c
            }
            None => {
                let mut c = Command::new(&self.program);
                c.current_dir(run.workdir);
                c
            }
        };
        let files = Files::create(self, run)?;
        command
            .args(Self::args(run, &files))
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .kill_on_drop(true);
        if let Some(procs) = scope.as_ref().map(|s| s.procs()).transpose()? {
            // SAFETY: between fork and exec the child only writes "0" to
            // an already open file (one write(2)); nothing allocates.
            unsafe {
                command.pre_exec(move || {
                    use std::io::Write;
                    (&procs).write_all(b"0")
                });
            }
        }
        let mut child = command.spawn().with_context(|| match run_as {
            Some(user) => format!("could not start the run as {user}"),
            None => format!("could not start {}", self.program),
        })?;
        if let Some(mut stdin) = child.stdin.take() {
            let input = run.input.to_owned();
            tokio::spawn(async move {
                use tokio::io::AsyncWriteExt;
                // If it fails, the run has died and reports that itself.
                let _ = stdin.write_all(input.as_bytes()).await;
            });
        }

        let output = tokio::time::timeout(timeout, child.wait_with_output())
            .await
            .with_context(|| format!("no answer within {}s", timeout.as_secs()))
            .and_then(|done| Ok(done?));
        let output = match (output, &scope, &self.cgroups) {
            (Ok(output), _, _) if output.status.success() => output,
            (result, Some(scope), Some(pool)) if scope.oom_kills() > 0 => {
                let limits = pool.limits();
                let detail = match result {
                    Ok(output) => format!("claude exited with {}", output.status),
                    Err(e) => format!("{e:#}"),
                };
                bail!(
                    "the run ran out of memory: past its limit of {} (+{} swap), \
                     the kernel stopped it ({detail})",
                    limits.memory,
                    limits.swap
                );
            }
            (result, _, _) => result?,
        };

        parse_reply(&output.stdout, || {
            format!(
                "claude exited with {}: {}",
                output.status,
                String::from_utf8_lossy(&output.stderr).trim()
            )
        })
    }
}

/// Claude Code's `--output-format json` result.
pub fn parse_reply(stdout: &[u8], detail: impl FnOnce() -> String) -> Result<Output> {
    #[derive(Deserialize)]
    struct Reply {
        result: Option<String>,
        #[serde(default)]
        is_error: bool,
        session_id: Option<String>,
    }
    let reply: Reply = serde_json::from_slice(stdout).with_context(detail)?;
    match reply.result {
        Some(text) if !reply.is_error => Ok(Output {
            text,
            session: reply.session_id,
        }),
        other => bail!("claude reported an error: {}", other.unwrap_or_default()),
    }
}

/// A conversation: a room's main timeline (`None`), or one of its threads.
pub type Conv = (OwnedRoomId, Option<String>);

pub struct Agent<H> {
    harness: H,
    rooms_dir: PathBuf,
    breaker: std::sync::Mutex<Breaker>,
    /// One lock per conversation (a room's main timeline, or one of its
    /// threads), so its turns come one after the other; conversations run
    /// side by side.
    conv_locks: std::sync::Mutex<HashMap<Conv, Arc<Mutex<()>>>>,
    /// One lock per room, for what the room's conversations share: its
    /// context mode and its memory notes.
    room_locks: std::sync::Mutex<HashMap<OwnedRoomId, Arc<Mutex<()>>>>,
    /// Per room, the last exchange a `digest` room still has to take into
    /// its memory (see [`Agent::reflect`]).
    pending_digests: std::sync::Mutex<HashMap<OwnedRoomId, Exchange>>,
    /// Rooms whose summaries are being written, so two replies in a row
    /// do not write the same ones twice.
    summarising: std::sync::Mutex<std::collections::HashSet<OwnedRoomId>>,
}

/// A message a turn answers: several when they came in while the
/// conversation's previous turn ran.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Said {
    pub sender: String,
    pub body: String,
}

impl Said {
    pub fn new(sender: impl Into<String>, body: impl Into<String>) -> Self {
        Self {
            sender: sender.into(),
            body: body.into(),
        }
    }
}

/// One message (or several) and its answer.
struct Exchange {
    sender: String,
    body: String,
    answer: String,
}

/// Where a room's context mode comes from.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Source {
    Command,
    Profile,
    Default,
}

impl<H: Harness> Agent<H> {
    pub fn new(harness: H, rooms_dir: PathBuf) -> Self {
        Self {
            harness,
            rooms_dir,
            breaker: std::sync::Mutex::new(Breaker::new(3, Duration::from_secs(300))),
            conv_locks: Default::default(),
            room_locks: Default::default(),
            pending_digests: Default::default(),
            summarising: Default::default(),
        }
    }

    /// The reply to post for `body`, sent by `sender` in `room_id` (in the
    /// thread rooted at `thread`, if any), whose human members (everyone but
    /// the bot) are `members`.
    #[cfg(test)]
    pub async fn reply(
        &self,
        room_id: &RoomId,
        thread: Option<&str>,
        sender: &str,
        body: &str,
        members: &[OwnedUserId],
    ) -> String {
        self.reply_with(
            room_id,
            thread,
            &[Said::new(sender, body)],
            members,
            None,
            &Link::default(),
        )
        .await
    }

    /// [`Agent::reply`] to one or more messages, giving the run the extra
    /// MCP servers in `mcp_config`; with one, the system prompt tells the
    /// agent to post with the `post` tool. In a room with `trace`, `link`
    /// gets the session viewer's link to the run before it starts.
    pub async fn reply_with(
        &self,
        room_id: &RoomId,
        thread: Option<&str>,
        said: &[Said],
        members: &[OwnedUserId],
        mcp_config: Option<&str>,
        link: &Link,
    ) -> String {
        let lock = self
            .conv_locks
            .lock()
            .unwrap()
            .entry((room_id.to_owned(), thread.map(str::to_owned)))
            .or_default()
            .clone();
        let _turn = lock.lock().await;

        if let State::Open(left) = self.breaker.lock().unwrap().state() {
            return format!(
                "_Agent paused after repeated failures; trying again in {} min._",
                left.as_secs().div_ceil(60)
            );
        }

        match self
            .run(room_id, thread, said, members, mcp_config, link)
            .await
        {
            Ok(text) => {
                self.breaker.lock().unwrap().success();
                text
            }
            Err(e) => {
                eprintln!("[{room_id}] agent failed: {e:#}");
                let opened = self.breaker.lock().unwrap().failure();
                if opened {
                    eprintln!("agent circuit open: pausing agent runs");
                }
                format!("_Agent error: {e}_")
            }
        }
    }

    fn room_lock(&self, room_id: &RoomId) -> Arc<Mutex<()>> {
        self.room_locks
            .lock()
            .unwrap()
            .entry(room_id.to_owned())
            .or_default()
            .clone()
    }

    /// The room's context mode and where it was set.
    async fn mode(dir: &Path, profile: &Profile) -> Result<(Mode, Source)> {
        if let Some(mode) = memory::read_override(dir)
            .await
            .context("the `context` file is invalid")?
        {
            return Ok((mode, Source::Command));
        }
        Ok(match profile.context {
            Some(mode) => (mode, Source::Profile),
            None if profile.resume => (Mode::Session, Source::Default),
            None => (Mode::Fresh, Source::Default),
        })
    }

    /// `!context` (with `arg` `None`): the room's context mode, and its
    /// notes in `digest` mode. `!context <mode>`: switch to it from the
    /// next message on; `default` goes back to room.toml.
    pub async fn context(&self, room_id: &RoomId, arg: Option<&str>) -> Result<String> {
        let dir = self.room_dir(room_id)?;
        let lock = self.room_lock(room_id);
        let _turn = lock.lock().await;
        let profile = Self::profile(&dir).await?;
        let file = dir.join("context");
        match arg.map(str::trim).filter(|a| !a.is_empty()) {
            None => {
                let (mode, source) = Self::mode(&dir, &profile).await?;
                let from = match source {
                    Source::Command => "set with `!context`",
                    Source::Profile => "from room.toml",
                    Source::Default => "the default",
                };
                let mut text = format!("Context: **{mode}** ({from}).");
                if let Mode::Digest(_) = mode {
                    match tokio::fs::read_to_string(dir.join("MEMORY.md")).await {
                        Ok(notes) if !notes.trim().is_empty() => {
                            text.push_str(&format!("\n\nThe room's notes:\n\n{}", notes.trim()))
                        }
                        _ => text.push_str("\n\nNo notes yet."),
                    }
                }
                text.push_str(&format!(
                    "\n\nSwitch with `!context <mode>`:\n{}",
                    Mode::HELP
                ));
                Ok(text)
            }
            Some(a) if a.eq_ignore_ascii_case("default") => {
                match tokio::fs::remove_file(&file).await {
                    Ok(()) => {}
                    Err(e) if e.kind() == std::io::ErrorKind::NotFound => {}
                    Err(e) => return Err(e.into()),
                }
                let (mode, _) = Self::mode(&dir, &profile).await?;
                Ok(format!(
                    "Context back to the room's default: **{mode}**, from the next message."
                ))
            }
            Some(a) => {
                let mode: Mode = a.parse()?;
                tokio::fs::create_dir_all(&dir).await?;
                tokio::fs::write(&file, format!("{mode}\n")).await?;
                let note = match mode {
                    Mode::Session => " Sessions saved earlier carry on; `!new` starts one over.",
                    Mode::Digest(_) => {
                        " After every reply a short extra run updates the room's notes; `!context` shows them."
                    }
                    Mode::Layered(_) => {
                        " Earlier days get summarised after replies, a few at a time; they are kept as notes in the room's `summaries/` folder, or where room.toml's `summaries` says."
                    }
                    _ => " Saved sessions are kept for when you switch back to `session`.",
                };
                Ok(format!(
                    "Context is now **{mode}**, from the next message.{note}"
                ))
            }
        }
    }

    /// Call after a reply is out, so the extra runs do not delay it. In
    /// `digest` mode: fold the room's last exchange into its notes
    /// (`MEMORY.md`). In `layered` mode: write the day and week summaries
    /// that are missing.
    pub async fn reflect(&self, room_id: &RoomId) {
        let pending = self.pending_digests.lock().unwrap().remove(room_id);
        if let Some(ex) = pending {
            let lock = self.room_lock(room_id);
            let _turn = lock.lock().await;
            if let Err(e) = self.digest(room_id, &ex).await {
                eprintln!("[{room_id}] could not update the room's notes: {e:#}");
            }
        }
        if !self.summarising.lock().unwrap().insert(room_id.to_owned()) {
            return;
        }
        if let Err(e) = self.summarise(room_id).await {
            eprintln!("[{room_id}] could not write summaries: {e:#}");
        }
        self.summarising.lock().unwrap().remove(room_id);
    }

    /// In `layered` mode: write the room's missing summaries, days first,
    /// then the weeks those complete. Without the room lock: it only adds
    /// files that replies read when they are there.
    async fn summarise(&self, room_id: &RoomId) -> Result<()> {
        let dir = self.room_dir(room_id)?;
        let profile = Self::profile(&dir).await?;
        let (Mode::Layered(_), _) = Self::mode(&dir, &profile).await? else {
            return Ok(());
        };
        let transcript = tokio::fs::read_to_string(dir.join("transcript.jsonl"))
            .await
            .unwrap_or_default();
        let msgs = layered::parse(&transcript, &[]);
        let today = layered::day_of(now());
        let (out_dir, prefix) = summaries_of(&dir, &profile);
        let name = profile.name.as_deref().unwrap_or(room_id.as_str());
        tokio::fs::create_dir_all(&out_dir).await?;
        // Locked down and small: it only writes text. As the room's own
        // user, so nothing of a `run_as` room runs as parley's.
        let small = Profile {
            model: Some("haiku".into()),
            timeout_secs: 120,
            run_as: profile.run_as.clone(),
            runtime: profile.runtime,
            pod_profile: profile.pod_profile.clone(),
            ..Profile::default()
        };
        loop {
            let have = read_summaries(&out_dir, &prefix).await;
            let jobs = layered::jobs(&msgs, today, &have);
            if jobs.is_empty() {
                return Ok(());
            }
            for job in jobs {
                let out = self
                    .harness
                    .run(&Run {
                        profile: &small,
                        system_prompt: job.system_prompt,
                        workdir: &dir,
                        input: &job.input,
                        session: None,
                        new_session: None,
                        persist: false,
                        mcp_config: None,
                    })
                    .await?;
                if out.text.trim().is_empty() {
                    bail!("the summary run for {} returned nothing", job.key);
                }
                let file = out_dir.join(format!("{prefix}{}.md", job.key));
                let note = layered::note(&job, name, room_id.as_str(), &prefix, today, &out.text);
                tokio::fs::write(&file, note).await?;
                println!("[{room_id}] wrote {}", file.display());
            }
        }
    }

    async fn digest(&self, room_id: &RoomId, ex: &Exchange) -> Result<()> {
        let dir = self.room_dir(room_id)?;
        let file = dir.join("MEMORY.md");
        let notes = tokio::fs::read_to_string(&file).await.ok();
        let input = memory::digest_input(notes.as_deref(), &ex.sender, &ex.body, &ex.answer);
        // Locked down and small: it only rewrites text. As the room's own
        // user, so nothing of a `run_as` room runs as parley's.
        let room = Self::profile(&dir).await?;
        let profile = Profile {
            model: Some("haiku".into()),
            timeout_secs: 120,
            run_as: room.run_as,
            runtime: room.runtime,
            pod_profile: room.pod_profile,
            ..Profile::default()
        };
        let out = self
            .harness
            .run(&Run {
                profile: &profile,
                system_prompt: memory::DIGEST_SYSTEM_PROMPT,
                workdir: &dir,
                input: &input,
                session: None,
                new_session: None,
                persist: false,
                mcp_config: None,
            })
            .await?;
        if out.text.trim().is_empty() {
            bail!("the digest run returned nothing");
        }
        tokio::fs::write(&file, out.text.trim().to_owned() + "\n").await?;
        Ok(())
    }

    /// Forget the session of the room's main timeline, or of one thread.
    /// Returns `None` if there was none, else the session's message count
    /// (unknown for sessions saved before parley counted them).
    pub async fn reset(&self, room_id: &RoomId, thread: Option<&str>) -> Result<Option<Saved>> {
        let file = self.session_file(&self.room_dir(room_id)?, thread)?;
        let saved = Saved::read(&file).await;
        match tokio::fs::remove_file(&file).await {
            Ok(()) => Ok(Some(saved.unwrap_or_default())),
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(None),
            Err(e) => Err(e.into()),
        }
    }

    /// Append one line to the room's transcript.
    pub async fn record(
        &self,
        room_id: &RoomId,
        thread: Option<&str>,
        sender: &str,
        body: &str,
    ) -> Result<()> {
        use tokio::io::AsyncWriteExt;
        let dir = self.room_dir(room_id)?;
        tokio::fs::create_dir_all(&dir).await?;
        let ts = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_secs())
            .unwrap_or_default();
        let mut line = serde_json::to_string(&serde_json::json!({
            "ts": ts, "sender": sender, "thread": thread, "body": body,
        }))?;
        line.push('\n');
        let mut f = tokio::fs::OpenOptions::new()
            .create(true)
            .append(true)
            .open(dir.join("transcript.jsonl"))
            .await?;
        f.write_all(line.as_bytes()).await?;
        // tokio writes in the background; without this the line may not be
        // on disk yet when the next one is appended or someone reads it.
        f.flush().await?;
        Ok(())
    }

    /// Whether an agent asked parley to restart (by creating the file
    /// `restart` next to `rooms/`). Consumes the request.
    pub fn take_restart_request(&self) -> bool {
        let Some(base) = self.rooms_dir.parent() else {
            return false;
        };
        std::fs::remove_file(base.join("restart")).is_ok()
    }

    /// Whether the room's profile says to post with the `post` tool rather
    /// than the run's final text. A missing or broken profile says no.
    /// The room's `max_depth` (the default for a room without a profile).
    pub async fn max_depth(&self, room_id: &RoomId) -> u32 {
        match self.room_dir(room_id) {
            Ok(dir) => Self::profile(&dir).await.unwrap_or_default().max_depth,
            Err(_) => Profile::default().max_depth,
        }
    }

    /// Whether this room's runs can read files themselves; only then may
    /// they post one with the `file` tool.
    pub async fn reads_files(&self, room_id: &RoomId) -> bool {
        match self.room_dir(room_id) {
            Ok(dir) => tools_read_files(&Self::profile(&dir).await.unwrap_or_default().tools),
            Err(_) => false,
        }
    }

    /// The Linux user the room's runs start as (`run_as`), if any.
    pub async fn run_as(&self, room_id: &RoomId) -> Option<String> {
        let dir = self.room_dir(room_id).ok()?;
        Self::profile(&dir).await.ok()?.run_as
    }

    /// The bot's name in this room (`display_name`), if it has its own.
    pub async fn display_name(&self, room_id: &RoomId) -> Option<String> {
        let dir = self.room_dir(room_id).ok()?;
        Self::profile(&dir)
            .await
            .ok()?
            .display_name
            .filter(|n| !n.trim().is_empty())
    }

    pub async fn replies_with_tool(&self, room_id: &RoomId) -> bool {
        match self.room_dir(room_id) {
            Ok(dir) => Self::profile(&dir)
                .await
                .is_ok_and(|p| p.reply == ReplyMode::Tool),
            Err(_) => false,
        }
    }

    /// Whether a message starts a run: always with `trigger = "message"`,
    /// never with `schedule`, and with `mention` only when `mentioned` (a
    /// Matrix mention of the bot), when the body names the bot (`names`),
    /// or when `thread` is one the bot already spoke in. A missing or
    /// broken profile says yes, so its error shows.
    pub async fn wakes(
        &self,
        room_id: &RoomId,
        thread: Option<&str>,
        body: &str,
        mentioned: bool,
    ) -> bool {
        let Ok(dir) = self.room_dir(room_id) else {
            return true;
        };
        let Ok(profile) = Self::profile(&dir).await else {
            return true;
        };
        match profile.trigger {
            Trigger::Message => true,
            Trigger::Schedule => false,
            Trigger::Mention => {
                mentioned
                    || names_in(body, &profile.names)
                    || match thread {
                        Some(t) => spoke_in(&dir.join("transcript.jsonl"), t).await,
                        None => false,
                    }
            }
        }
    }

    /// Whether the room's profile says to answer main-timeline messages in
    /// a new thread. A missing or broken profile says no.
    /// What `room_id` does with voice messages.
    pub async fn voice(&self, room_id: &RoomId) -> crate::voice::Voice {
        match self.room_dir(room_id) {
            Ok(dir) => Self::profile(&dir)
                .await
                .map_or(crate::voice::Voice::Off, |p| p.voice),
            Err(_) => crate::voice::Voice::Off,
        }
    }

    /// Where to keep the media of event `event_id` in `room_id`:
    /// `media/<event id>.<ext>` in the room's folder (created).
    pub async fn media_file(&self, room_id: &RoomId, event_id: &str, ext: &str) -> Result<PathBuf> {
        let name = event_id.trim_start_matches('$');
        if name.is_empty() || name.contains('/') || name.contains("..") {
            bail!("refusing event ID {event_id:?}");
        }
        let dir = self.room_dir(room_id)?.join("media");
        tokio::fs::create_dir_all(&dir).await?;
        Ok(dir.join(format!("{name}.{ext}")))
    }

    pub async fn starts_threads(&self, room_id: &RoomId) -> bool {
        match self.room_dir(room_id) {
            Ok(dir) => Self::profile(&dir).await.is_ok_and(|p| p.threads),
            Err(_) => false,
        }
    }

    /// What a turn in `room_id`, answering `thread`, may read and post to,
    /// and what was wrong with the room's grants. Grants name rooms by ID,
    /// or by the `name` in their room.toml.
    pub async fn access(
        &self,
        room_id: &RoomId,
        thread: Option<&str>,
    ) -> Result<(crate::access::Access, Vec<String>)> {
        let profile = Self::profile(&self.room_dir(room_id)?).await?;
        let names = self.room_names().await;
        Ok(crate::access::Access::new(
            room_id.as_str(),
            profile.name.as_deref(),
            thread,
            &profile.access,
            &names,
        ))
    }

    /// Room names (the `name` in each room.toml) to room IDs.
    pub async fn room_names(&self) -> HashMap<String, String> {
        let mut names = HashMap::new();
        if let Ok(mut entries) = tokio::fs::read_dir(&self.rooms_dir).await {
            while let Ok(Some(entry)) = entries.next_entry().await {
                let id = entry.file_name().to_string_lossy().into_owned();
                if !id.starts_with('!') {
                    continue;
                }
                if let Ok(Profile { name: Some(n), .. }) = Self::profile(&entry.path()).await {
                    names.insert(n, id);
                }
            }
        }
        names
    }

    async fn profile(dir: &Path) -> Result<Profile> {
        match tokio::fs::read_to_string(dir.join("room.toml")).await {
            Ok(text) => toml::from_str(&text).context("room.toml is invalid"),
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(Profile::default()),
            Err(e) => Err(e).context("could not read room.toml"),
        }
    }

    fn room_dir(&self, room_id: &RoomId) -> Result<PathBuf> {
        // Room IDs come from the homeserver; still, never let one name a
        // folder outside rooms/.
        let id = room_id.as_str();
        if id.contains('/') || id.contains("..") {
            bail!("refusing room ID {id:?}");
        }
        Ok(self.rooms_dir.join(id))
    }

    fn session_file(&self, dir: &Path, thread: Option<&str>) -> Result<PathBuf> {
        Ok(match thread {
            None => dir.join("session"),
            Some(root) => {
                if root.contains('/') || root.contains("..") {
                    bail!("refusing thread ID {root:?}");
                }
                dir.join("threads").join(format!("{root}.session"))
            }
        })
    }

    async fn run(
        &self,
        room_id: &RoomId,
        thread: Option<&str>,
        said: &[Said],
        members: &[OwnedUserId],
        mcp_config: Option<&str>,
        link: &Link,
    ) -> Result<String> {
        let dir = self.room_dir(room_id)?;
        tokio::fs::create_dir_all(&dir).await?;

        let profile = Self::profile(&dir).await?;
        if let Some(user) = &profile.run_as {
            crate::confine::check_user(user)?;
            // Parley could not enter a folder of that user, and Claude
            // Code files sessions by folder: the wrapper keeps it fixed.
            if profile.workdir.is_some() {
                bail!("room.toml: `workdir` cannot be combined with `run_as`");
            }
        }

        // Fail closed: a capable room stops working as soon as someone
        // who is not on its list is in it.
        if let Some(allowed) = &profile.members {
            let strangers: Vec<_> = members.iter().filter(|m| !allowed.contains(m)).collect();
            if !strangers.is_empty() {
                let names: Vec<_> = strangers.iter().map(|m| m.as_str()).collect();
                return Ok(format!(
                    "_Not running: this room's profile does not allow {}._",
                    names.join(", ")
                ));
            }
        }

        let prompt_file = dir.join("SYSTEM.md");
        let system_prompt = match tokio::fs::read_to_string(&prompt_file).await {
            Ok(text) => text,
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => {
                // Write the default out, so it is there to read and edit.
                tokio::fs::write(&prompt_file, DEFAULT_SYSTEM_PROMPT).await?;
                println!("[{room_id}] wrote default {}", prompt_file.display());
                DEFAULT_SYSTEM_PROMPT.to_owned()
            }
            Err(e) => return Err(e).context("could not read SYSTEM.md"),
        };
        let system_prompt = match mcp_config {
            Some(_) => system_prompt + crate::post::PROMPT_NOTE,
            None => system_prompt,
        };
        let system_prompt = match (&profile.run_as, mcp_config) {
            (Some(_), Some(_)) => system_prompt + crate::confine::PROMPT_NOTE,
            _ => system_prompt,
        };

        let (mode, _) = Self::mode(&dir, &profile).await?;
        if profile.runtime == Runtime::AgentPlatform {
            crate::platform::check(&profile, mode.resumes(), mcp_config.is_some())?;
        }
        let session_file = self.session_file(&dir, thread)?;
        let saved = if mode.resumes() {
            Saved::read(&session_file).await
        } else {
            None
        };
        let session = saved.as_ref().map(|s| s.id.clone());

        let message = said
            .iter()
            .map(|s| format!("[{}] {}", s.sender, s.body))
            .collect::<Vec<_>>()
            .join("\n\n");
        let bodies: Vec<&str> = said.iter().map(|s| s.body.as_str()).collect();
        let input = match mode {
            Mode::Session | Mode::Fresh => message.clone(),
            Mode::Window(n) | Mode::Digest(n) => {
                let transcript = tokio::fs::read_to_string(dir.join("transcript.jsonl"))
                    .await
                    .unwrap_or_default();
                let history = memory::window(&transcript, n, &bodies);
                let notes = match mode {
                    Mode::Digest(_) => tokio::fs::read_to_string(dir.join("MEMORY.md")).await.ok(),
                    _ => None,
                };
                memory::with_history(notes.as_deref(), &history, &message)
            }
            Mode::Layered(n) => {
                let path = dir.join("transcript.jsonl");
                let transcript = tokio::fs::read_to_string(&path).await.unwrap_or_default();
                let msgs = layered::parse(&transcript, &bodies);
                let (sum_dir, prefix) = summaries_of(&dir, &profile);
                let have = read_summaries(&sum_dir, &prefix).await;
                layered::input(
                    &msgs,
                    thread,
                    n,
                    layered::day_of(now()),
                    &have,
                    // A `run_as` user or a pod cannot read this file.
                    (profile.run_as.is_none() && profile.runtime == Runtime::Local)
                        .then(|| path.display().to_string())
                        .as_deref(),
                    &message,
                )
            }
        };
        let workdir = profile.workdir.clone().unwrap_or_else(|| dir.clone());
        // With a session viewer, name a new session up front and say where
        // to watch it; Claude Code keeps the ID when it resumes one.
        // The viewer reads parley's user's sessions, not a `run_as` user's.
        let trace = profile.trace.as_ref().filter(|_| profile.run_as.is_none());
        let new_session = match (trace, &session) {
            (Some(_), None) => Some(new_session_id()?),
            _ => None,
        };
        let watch = trace
            .zip(session.as_ref().or(new_session.as_ref()))
            .map(|(base, id)| trace_link(base, id));
        let call = profile
            .call
            .as_ref()
            .zip(profile.name.as_ref())
            .map(|(base, name)| call_link(base, name));
        let links: Vec<String> = watch.into_iter().chain(call).collect();
        if !links.is_empty() {
            *link.lock().unwrap() = Some(links.join(" · "));
        }
        let run = Run {
            profile: &profile,
            system_prompt: &system_prompt,
            workdir: &workdir,
            input: &input,
            session: session.as_deref(),
            new_session: new_session.as_deref(),
            persist: mode.resumes() || trace.is_some(),
            mcp_config,
        };
        match self.harness.run(&run).await {
            Ok(out) => {
                if let Mode::Digest(_) = mode {
                    self.pending_digests.lock().unwrap().insert(
                        room_id.to_owned(),
                        Exchange {
                            sender: said.last().map(|s| s.sender.clone()).unwrap_or_default(),
                            body: match said {
                                [one] => one.body.clone(),
                                _ => message.clone(),
                            },
                            answer: out.text.clone(),
                        },
                    );
                }
                if let (true, Some(id)) = (mode.resumes(), &out.session) {
                    if let Some(parent) = session_file.parent() {
                        tokio::fs::create_dir_all(parent).await?;
                    }
                    // A resumed session may come back under a new ID; it is
                    // still the same conversation, so the count carries on.
                    let messages = match &saved {
                        Some(s) => s.messages.map(|n| n + 1),
                        None => Some(1),
                    };
                    let saved = Saved {
                        id: id.clone(),
                        messages,
                    };
                    tokio::fs::write(&session_file, saved.to_string()).await?;
                }
                Ok(out.text)
            }
            Err(e) => {
                if session.is_some() {
                    // A broken session would fail every turn; start over next time.
                    let _ = tokio::fs::remove_file(&session_file).await;
                    return Err(e.context("session reset; the next message starts fresh"));
                }
                Err(e)
            }
        }
    }
}

/// The links under a turn's first post (its session, calling the agent),
/// once known: set by
/// [`Agent::reply_with`], taken by the turn's first post.
pub type Link = Arc<std::sync::Mutex<Option<String>>>;

/// The session viewer's page of session `id`, as a Markdown link.
pub fn trace_link(base: &str, id: &str) -> String {
    format!("[🔍 sessie]({}/sessions/{id})", base.trim_end_matches('/'))
}

/// The call page, opened on the agent of the room called `name`, as a
/// Markdown link.
pub fn call_link(base: &str, name: &str) -> String {
    format!("[📞 bel]({}/#{name})", base.trim_end_matches('/'))
}

/// A random (version 4) UUID, the form Claude Code wants for `--session-id`.
fn new_session_id() -> Result<String> {
    use std::io::Read;
    let mut b = [0u8; 16];
    std::fs::File::open("/dev/urandom")?.read_exact(&mut b)?;
    b[6] = (b[6] & 0x0f) | 0x40;
    b[8] = (b[8] & 0x3f) | 0x80;
    let h: String = b.iter().map(|x| format!("{x:02x}")).collect();
    Ok(format!(
        "{}-{}-{}-{}-{}",
        &h[..8],
        &h[8..12],
        &h[12..16],
        &h[16..20],
        &h[20..]
    ))
}

fn now() -> u64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or_default()
}

/// Where a room's summary notes go, and the prefix of their file names.
fn summaries_of(dir: &Path, profile: &Profile) -> (PathBuf, String) {
    let folder = profile
        .summaries
        .clone()
        .unwrap_or_else(|| dir.join("summaries"));
    let prefix = profile
        .name
        .as_ref()
        .map(|n| format!("{n} "))
        .unwrap_or_default();
    (folder, prefix)
}

/// The summaries in `dir` named `<prefix><key>.md`, by key, without their
/// frontmatter.
async fn read_summaries(dir: &Path, prefix: &str) -> HashMap<String, String> {
    let mut out = HashMap::new();
    let Ok(mut entries) = tokio::fs::read_dir(dir).await else {
        return out;
    };
    while let Ok(Some(entry)) = entries.next_entry().await {
        let path = entry.path();
        let Some(key) = path
            .file_name()
            .and_then(|n| n.to_str())
            .and_then(|n| n.strip_suffix(".md"))
            .and_then(|n| n.strip_prefix(prefix))
        else {
            continue;
        };
        if let Ok(text) = tokio::fs::read_to_string(&path).await {
            out.insert(key.to_owned(), layered::strip_frontmatter(&text).to_owned());
        }
    }
    out
}

/// Whether a `tools` setting lets a run read files.
fn tools_read_files(tools: &str) -> bool {
    tools
        .split(',')
        .any(|t| matches!(t.trim(), "default" | "Read" | "Bash"))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn which_tools_read_files() {
        assert!(tools_read_files("default"));
        assert!(tools_read_files("Grep, Read"));
        assert!(tools_read_files("Bash"));
        assert!(!tools_read_files(""));
        assert!(!tools_read_files("WebSearch"));
    }
    use std::{collections::VecDeque, time::Instant};

    use anyhow::anyhow;
    use matrix_sdk::ruma::OwnedRoomId;

    fn room(id: &str) -> OwnedRoomId {
        RoomId::parse(id).unwrap()
    }

    // ---- ClaudeCode against fake programs ----

    /// A fake `claude`: an executable shell script with `body` in `dir`.
    fn script(dir: &Path, body: &str) -> String {
        // Written by a separate `sh`, not by this process: tests run in
        // parallel threads, and a child forked by another test while we held
        // the file open for writing makes Linux refuse to exec it
        // ("Text file busy").
        use std::io::Write;
        let path = dir.join("fake-claude");
        let mut sh = std::process::Command::new("/bin/sh")
            .args(["-c", "cat > \"$1\" && chmod 755 \"$1\"", "sh"])
            .arg(&path)
            .stdin(std::process::Stdio::piped())
            .spawn()
            .unwrap();
        sh.stdin
            .take()
            .unwrap()
            .write_all(format!("#!/bin/sh\n{body}\n").as_bytes())
            .unwrap();
        assert!(sh.wait().unwrap().success());
        path.to_str().unwrap().to_owned()
    }

    /// A fake-program harness plus the timeout its runs get.
    struct Cc(ClaudeCode, Duration);

    fn claude(program: String, timeout: Duration) -> Cc {
        Cc(ClaudeCode::new(program), timeout)
    }

    impl Cc {
        /// Run with the default (locked-down) profile. Profiles count
        /// whole seconds; tests want less, so the timeout is applied here.
        async fn run(&self, system_prompt: &str, workdir: &Path, input: &str) -> Result<String> {
            let profile = Profile {
                timeout_secs: 60,
                ..Profile::default()
            };
            let run = Run {
                profile: &profile,
                system_prompt,
                workdir,
                input,
                session: None,
                new_session: None,
                persist: false,
                mcp_config: None,
            };
            match tokio::time::timeout(self.1, self.0.run(&run)).await {
                Ok(r) => r.map(|o| o.text),
                Err(_) => bail!("no answer within {:?}", self.1),
            }
        }
    }

    /// A harness whose runs get cgroups in `cg`, a plain folder.
    fn claude_in(program: String, cg: &Path, slots: usize) -> Cc {
        let pool = crate::cgroup::Pool::at(cg, Default::default()).unwrap();
        Cc(
            ClaudeCode {
                cgroups: Some(Arc::new(pool)),
                slots: Arc::new(tokio::sync::Semaphore::new(slots)),
                ..ClaudeCode::new(program)
            },
            Duration::from_secs(10),
        )
    }

    #[tokio::test]
    async fn claude_code_runs_in_a_cgroup_of_its_own() {
        let tmp = tempfile::tempdir().unwrap();
        let cg = tempfile::tempdir().unwrap();
        let cc = claude_in(
            script(tmp.path(), r#"echo '{"result":"hi","is_error":false}'"#),
            cg.path(),
            4,
        );
        assert_eq!(cc.run("sys", tmp.path(), "x").await.unwrap(), "hi");
        // The child wrote itself into the run's cgroup before exec.
        let run = cg.path().join("run-0");
        assert_eq!(
            std::fs::read_to_string(run.join("cgroup.procs")).unwrap(),
            "0"
        );
        assert_eq!(
            std::fs::read_to_string(run.join("memory.max")).unwrap(),
            "6G"
        );
        assert_eq!(
            std::fs::read_to_string(run.join("cgroup.kill")).unwrap(),
            "1"
        );
    }

    /// One `run_as` run through a fake sudo, with the real `claude` a
    /// script that leaves a mark if it is ever started.
    async fn run_as_paul(sudo_body: &str, tmp: &Path, cg: &Path) -> Result<Output> {
        let bin = tmp.join("bin");
        std::fs::create_dir_all(&bin).unwrap();
        let sudo = script(&bin, sudo_body);
        std::fs::create_dir_all(tmp.join("parley-paul")).unwrap();
        let cc = ClaudeCode {
            sudo,
            run_dirs: tmp.into(),
            ..claude_in(
                script(tmp, &format!("touch {}/fell-back", tmp.display())),
                cg,
                4,
            )
            .0
        };
        let profile = Profile {
            timeout_secs: 10,
            run_as: Some("paul".into()),
            ..Profile::default()
        };
        cc.run(&Run {
            profile: &profile,
            system_prompt: "the secret prompt",
            workdir: tmp,
            input: "the secret message",
            session: None,
            new_session: None,
            persist: false,
            mcp_config: Some("/run/parley-paul/run-x.json"),
        })
        .await
    }

    #[tokio::test]
    async fn run_as_goes_through_sudo_with_nothing_of_parley() {
        let tmp = tempfile::tempdir().unwrap();
        let cg = tempfile::tempdir().unwrap();
        let out = tmp.path().display().to_string();
        let body = format!(
            "printf '%s\\n' \"$@\" > {out}/args\n\
             export -p > {out}/env\n\
             pwd > {out}/pwd\n\
             IFS= read -r line\n\
             printf '%s' \"$line\" > {out}/stdin\n\
             for f in {out}/parley-paul/prompt-*; do\n\
             IFS= read -r line < \"$f\"\n\
             printf '%s' \"$line\" > {out}/prompt\n\
             done\n\
             echo '{{\"result\":\"hi\",\"is_error\":false}}'"
        );
        // Cargo sets this for the test process; the child must not get it.
        assert!(std::env::var_os("CARGO_MANIFEST_DIR").is_some());
        let reply = run_as_paul(&body, tmp.path(), cg.path()).await.unwrap();
        assert_eq!(reply.text, "hi");

        let read = |f: &str| std::fs::read_to_string(tmp.path().join(f)).unwrap();
        let args = read("args");
        let args: Vec<&str> = args.lines().collect();
        assert_eq!(
            args[..5],
            [
                "-n",
                "-u",
                "paul",
                "/run/current-system/sw/bin/paul-claude",
                "-p"
            ]
        );
        assert!(!args.iter().any(|a| a.contains("secret")), "{args:?}");
        assert_eq!(read("prompt"), "the secret prompt");
        let left = std::fs::read_dir(tmp.path().join("parley-paul")).unwrap();
        assert_eq!(left.count(), 0, "the prompt file is removed");
        assert!(args.contains(&"/run/parley-paul/run-x.json"), "{args:?}");
        assert_eq!(read("stdin"), "the secret message");
        assert_eq!(read("pwd").trim(), "/");
        assert!(!read("env").contains("CARGO_MANIFEST_DIR"));
        // Limits still apply: the child joined the run's cgroup.
        assert_eq!(
            std::fs::read_to_string(cg.path().join("run-0/cgroup.procs")).unwrap(),
            "0"
        );
    }

    #[tokio::test]
    async fn run_as_fails_closed_when_sudo_fails() {
        let tmp = tempfile::tempdir().unwrap();
        let cg = tempfile::tempdir().unwrap();
        let e = run_as_paul(
            "echo 'a password is required' >&2; exit 1",
            tmp.path(),
            cg.path(),
        )
        .await
        .err()
        .expect("the run must fail");
        assert!(format!("{e:#}").contains("a password is required"), "{e:#}");
        assert!(!tmp.path().join("fell-back").exists());
    }

    #[tokio::test]
    async fn run_as_needs_a_cgroup() {
        let tmp = tempfile::tempdir().unwrap();
        let mark = tmp.path().join("started");
        let sudo = script(tmp.path(), &format!("touch {}", mark.display()));
        let cc = ClaudeCode {
            sudo,
            ..ClaudeCode::new("/bin/false".into())
        };
        let profile = Profile {
            run_as: Some("paul".into()),
            ..Profile::default()
        };
        let e = cc
            .run(&Run {
                profile: &profile,
                system_prompt: "sys",
                workdir: tmp.path(),
                input: "x",
                session: None,
                new_session: None,
                persist: false,
                mcp_config: None,
            })
            .await
            .err()
            .expect("the run must fail");
        assert!(format!("{e:#}").contains("no cgroup"), "{e:#}");
        assert!(!mark.exists());
    }

    #[tokio::test]
    async fn claude_code_says_when_a_run_ran_out_of_memory() {
        let tmp = tempfile::tempdir().unwrap();
        let cg = tempfile::tempdir().unwrap();
        let events = cg.path().join("run-0/memory.events");
        let cc = claude_in(
            script(
                tmp.path(),
                &format!(
                    "printf 'oom 1\\noom_kill 1\\n' > '{}'; exit 137",
                    events.display()
                ),
            ),
            cg.path(),
            4,
        );
        let err = format!("{:#}", cc.run("sys", tmp.path(), "x").await.unwrap_err());
        assert!(err.contains("ran out of memory"), "{err}");
        assert!(err.contains("6G"), "{err}");
    }

    #[tokio::test]
    async fn claude_code_runs_wait_for_a_free_slot() {
        let tmp = tempfile::tempdir().unwrap();
        let cg = tempfile::tempdir().unwrap();
        // Each run notes when it starts and ends; with one slot they
        // must not overlap.
        let log = tmp.path().join("log");
        let cc = Arc::new(claude_in(
            script(
                tmp.path(),
                &format!(
                    "echo start >> '{0}'; sleep 0.3; echo end >> '{0}'; \
                     echo '{{\"result\":\"hi\",\"is_error\":false}}'",
                    log.display()
                ),
            ),
            cg.path(),
            1,
        ));
        let dir = tmp.path().to_owned();
        let (a, b) = tokio::join!(cc.run("sys", &dir, "a"), cc.run("sys", &dir, "b"));
        assert_eq!(a.unwrap(), "hi");
        assert_eq!(b.unwrap(), "hi");
        assert_eq!(
            std::fs::read_to_string(&log).unwrap(),
            "start\nend\nstart\nend\n"
        );
    }

    #[tokio::test]
    async fn claude_code_returns_result() {
        let tmp = tempfile::tempdir().unwrap();
        let cc = claude(
            script(tmp.path(), r#"echo '{"result":"hi","is_error":false}'"#),
            Duration::from_secs(10),
        );
        assert_eq!(
            cc.run("sys", tmp.path(), "[Kas] hello").await.unwrap(),
            "hi"
        );
    }

    #[tokio::test]
    async fn claude_code_is_error_is_an_error() {
        let tmp = tempfile::tempdir().unwrap();
        let cc = claude(
            script(tmp.path(), r#"echo '{"result":"boom","is_error":true}'"#),
            Duration::from_secs(10),
        );
        let err = cc.run("sys", tmp.path(), "x").await.unwrap_err();
        assert!(format!("{err:#}").contains("boom"), "{err:#}");
    }

    #[tokio::test]
    async fn claude_code_missing_result_is_an_error() {
        let tmp = tempfile::tempdir().unwrap();
        let cc = claude(
            script(tmp.path(), r#"echo '{"is_error":false}'"#),
            Duration::from_secs(10),
        );
        assert!(cc.run("sys", tmp.path(), "x").await.is_err());
    }

    #[tokio::test]
    async fn claude_code_non_json_reports_status_and_stderr() {
        let tmp = tempfile::tempdir().unwrap();
        let cc = claude(
            script(tmp.path(), "echo 'not json'; echo 'it broke' >&2; exit 1"),
            Duration::from_secs(10),
        );
        let err = format!("{:#}", cc.run("sys", tmp.path(), "x").await.unwrap_err());
        assert!(err.contains("it broke"), "{err}");
        assert!(err.contains("exit status: 1"), "{err}");
    }

    #[tokio::test]
    async fn claude_code_times_out() {
        let tmp = tempfile::tempdir().unwrap();
        let cc = claude(
            script(tmp.path(), "exec sleep 10"),
            Duration::from_millis(200),
        );
        let start = Instant::now();
        let err = format!("{:#}", cc.run("sys", tmp.path(), "x").await.unwrap_err());
        assert!(
            start.elapsed() < Duration::from_secs(5),
            "took {:?}",
            start.elapsed()
        );
        assert!(err.contains("no answer within"), "{err}");
    }

    #[tokio::test]
    async fn claude_code_missing_program_fails_to_start() {
        let tmp = tempfile::tempdir().unwrap();
        let missing = tmp.path().join("nope").to_str().unwrap().to_owned();
        let err = format!(
            "{:#}",
            claude(missing, Duration::from_secs(1))
                .run("s", tmp.path(), "x")
                .await
                .unwrap_err()
        );
        assert!(err.contains("could not start"), "{err}");
    }

    #[tokio::test]
    async fn claude_code_passes_lockdown_args_and_runs_in_workdir() {
        let tmp = tempfile::tempdir().unwrap();
        let workdir = tmp.path().join("room");
        std::fs::create_dir(&workdir).unwrap();
        let files = files_dir(tmp.path().join("files")).unwrap();
        let dump = tmp.path().join("dump");
        // Arguments, then what the files and stdin hold.
        let body = format!(
            r#"pwd -P > '{d}'
for a in "$@"; do printf '<%s>\n' "$a"; done >> '{d}'
cat '{f}'/prompt-* > '{d}.prompt'
cat '{f}'/mcp-* > '{d}.mcp'
cat > '{d}.stdin'
stat -c %a '{f}' '{f}'/* > '{d}.modes'
echo '{{"result":"ok"}}'"#,
            d = dump.display(),
            f = files.display(),
        );
        let cc = ClaudeCode {
            files: files.clone(),
            ..ClaudeCode::new(script(tmp.path(), &body))
        };
        let profile = Profile {
            timeout_secs: 10,
            ..Profile::default()
        };
        // Longer than one argument may be (128 KiB).
        let input = format!("[Kas] secret {}", "x".repeat(200_000));
        let reply = cc
            .run(&Run {
                profile: &profile,
                system_prompt: "secret prompt",
                workdir: &workdir,
                input: &input,
                session: None,
                new_session: None,
                persist: false,
                mcp_config: Some("secret token"),
            })
            .await
            .unwrap();
        assert_eq!(reply.text, "ok"); // is_error defaults to false

        let read = |ext: &str| std::fs::read_to_string(format!("{}{ext}", dump.display())).unwrap();
        assert_eq!(read(".prompt"), "secret prompt");
        assert_eq!(read(".mcp"), "secret token");
        assert!(read(".stdin") == input);
        assert_eq!(read(".modes"), "700\n600\n600\n");
        assert_eq!(std::fs::read_dir(&files).unwrap().count(), 0, "removed");

        let dump = read("");
        assert!(!dump.contains("secret"), "{dump}");
        let mut lines = dump.lines();
        let pwd = lines.next().unwrap();
        assert_eq!(Path::new(pwd), workdir.canonicalize().unwrap());
        let args: Vec<&str> = lines.collect();
        assert!(args[2].starts_with(&format!("<{}/prompt-", files.display())));
        assert!(args[7].starts_with(&format!("<{}/mcp-", files.display())));
        assert_eq!(
            [&args[..2], &args[3..7], &args[8..]].concat(),
            [
                "<-p>",
                "<--system-prompt-file>",
                "<--tools>",
                "<>",
                "<--strict-mcp-config>",
                "<--mcp-config>",
                "<--allowedTools>",
                "<mcp__parley__post>",
                "<--permission-prompt-tool>",
                "<mcp__parley__approve>",
                "<--disallowedTools>",
                "<mcp__parley__approve>",
                "<--setting-sources>",
                "<>",
                "<--disable-slash-commands>",
                "<--no-session-persistence>",
                "<--output-format>",
                "<json>",
            ]
        );
    }

    #[test]
    fn the_run_as_user_can_read_its_prompt_file() {
        let tmp = tempfile::tempdir().unwrap();
        std::fs::create_dir(tmp.path().join("parley-paul")).unwrap();
        let cc = ClaudeCode {
            run_dirs: tmp.path().into(),
            ..ClaudeCode::new("claude".into())
        };
        let profile = Profile {
            run_as: Some("paul".into()),
            ..Profile::default()
        };
        let files = Files::create(
            &cc,
            &Run {
                profile: &profile,
                system_prompt: "s",
                workdir: Path::new("/"),
                input: "x",
                session: None,
                new_session: None,
                persist: false,
                mcp_config: Some("/run/parley-paul/run-x.json"),
            },
        )
        .unwrap();
        let mode = files.prompt.as_file().metadata().unwrap().permissions();
        assert_eq!(mode.mode() & 0o777, 0o640);
        assert!(files.mcp_config.is_none(), "it is a path already");
    }

    #[test]
    fn files_dir_starts_empty() {
        let tmp = tempfile::tempdir().unwrap();
        let dir = files_dir(tmp.path().join("run")).unwrap();
        std::fs::write(dir.join("prompt-old"), "x").unwrap();
        files_dir(dir.clone()).unwrap();
        assert_eq!(std::fs::read_dir(&dir).unwrap().count(), 0);
    }

    // ---- Agent with a fake harness ----

    #[derive(Debug, Clone)]
    struct Call {
        system_prompt: String,
        workdir: PathBuf,
        input: String,
        session: Option<String>,
        new_session: Option<String>,
        persist: bool,
    }

    /// Records calls; answers from `results` (then "ok"). With `sleepy`, a
    /// body that is a number makes the run take that many milliseconds and
    /// log "start <n>" / "end <n>".
    #[derive(Default)]
    struct Fake {
        calls: std::sync::Mutex<Vec<Call>>,
        results: std::sync::Mutex<VecDeque<Result<String>>>,
        log: std::sync::Mutex<Vec<String>>,
        sleepy: bool,
    }

    impl Fake {
        fn failing(n: usize) -> Self {
            let f = Fake::default();
            for i in 0..n {
                f.results
                    .lock()
                    .unwrap()
                    .push_back(Err(anyhow!("fail {i}")));
            }
            f
        }
        fn calls(&self) -> Vec<Call> {
            self.calls.lock().unwrap().clone()
        }
    }

    impl Harness for Fake {
        async fn run(&self, run: &Run<'_>) -> Result<Output> {
            let input = run.input;
            self.calls.lock().unwrap().push(Call {
                system_prompt: run.system_prompt.to_owned(),
                workdir: run.workdir.to_owned(),
                input: input.to_owned(),
                session: run.session.map(ToOwned::to_owned),
                new_session: run.new_session.map(ToOwned::to_owned),
                persist: run.persist,
            });
            if self.sleepy {
                let n = input.rsplit(' ').next().unwrap().to_owned();
                self.log.lock().unwrap().push(format!("start {n}"));
                tokio::time::sleep(Duration::from_millis(n.parse().unwrap())).await;
                self.log.lock().unwrap().push(format!("end {n}"));
            }
            let text = self
                .results
                .lock()
                .unwrap()
                .pop_front()
                .unwrap_or_else(|| Ok("ok".into()))?;
            let n = self.calls.lock().unwrap().len();
            Ok(Output {
                text,
                session: Some(format!("sess-{n}")),
            })
        }
    }

    #[tokio::test]
    async fn writes_default_system_prompt_and_passes_it() {
        let tmp = tempfile::tempdir().unwrap();
        let agent = Agent::new(Fake::default(), tmp.path().join("rooms"));
        let r = room("!abc:example.org");
        assert_eq!(agent.reply(&r, None, "Kas", "hello", &[]).await, "ok");

        let dir = tmp.path().join("rooms").join("!abc:example.org");
        let on_disk = std::fs::read_to_string(dir.join("SYSTEM.md")).unwrap();
        assert_eq!(on_disk, DEFAULT_SYSTEM_PROMPT);
        let calls = agent.harness.calls();
        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0].system_prompt, DEFAULT_SYSTEM_PROMPT);
        assert_eq!(calls[0].workdir, dir);
        assert_eq!(calls[0].input, "[Kas] hello");
    }

    #[tokio::test]
    async fn edited_system_prompt_is_used_next_time() {
        let tmp = tempfile::tempdir().unwrap();
        let agent = Agent::new(Fake::default(), tmp.path().to_owned());
        let r = room("!abc:example.org");
        agent.reply(&r, None, "Kas", "one", &[]).await;
        std::fs::write(
            tmp.path().join(r.as_str()).join("SYSTEM.md"),
            "Be a pirate.",
        )
        .unwrap();
        agent.reply(&r, None, "Camille", "two", &[]).await;

        let calls = agent.harness.calls();
        assert_eq!(calls[1].system_prompt, "Be a pirate.");
        assert_eq!(calls[1].input, "[Camille] two");
    }

    #[tokio::test]
    async fn rooms_have_separate_folders() {
        let tmp = tempfile::tempdir().unwrap();
        let agent = Agent::new(Fake::default(), tmp.path().to_owned());
        agent
            .reply(&room("!a:example.org"), None, "Kas", "x", &[])
            .await;
        agent
            .reply(&room("!b:example.org"), None, "Kas", "y", &[])
            .await;
        let calls = agent.harness.calls();
        assert_ne!(calls[0].workdir, calls[1].workdir);
        assert!(tmp.path().join("!a:example.org/SYSTEM.md").exists());
        assert!(tmp.path().join("!b:example.org/SYSTEM.md").exists());
    }

    #[tokio::test]
    async fn input_is_sender_in_brackets_then_body() {
        let tmp = tempfile::tempdir().unwrap();
        let agent = Agent::new(Fake::default(), tmp.path().to_owned());
        agent
            .reply(
                &room("!a:example.org"),
                None,
                "Kas Buunk",
                "multi\nline",
                &[],
            )
            .await;
        assert_eq!(agent.harness.calls()[0].input, "[Kas Buunk] multi\nline");
    }

    #[tokio::test]
    async fn messages_answered_together_are_one_input() {
        let tmp = tempfile::tempdir().unwrap();
        let agent = Agent::new(Fake::default(), tmp.path().to_owned());
        let said = [Said::new("Kas", "one"), Said::new("Camille", "two")];
        agent
            .reply_with(
                &room("!a:example.org"),
                None,
                &said,
                &[],
                None,
                &Link::default(),
            )
            .await;
        assert_eq!(agent.harness.calls()[0].input, "[Kas] one\n\n[Camille] two");
    }

    #[tokio::test]
    async fn trace_names_a_new_session_and_links_to_it() {
        let tmp = tempfile::tempdir().unwrap();
        let agent = Agent::new(Fake::default(), tmp.path().to_owned());
        let r = room("!a:example.org");
        let dir = tmp.path().join(r.as_str());
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(
            dir.join("room.toml"),
            "trace = \"https://agents.example/\"\n",
        )
        .unwrap();
        let link = Link::default();
        agent
            .reply_with(&r, None, &[Said::new("Kas", "hi")], &[], None, &link)
            .await;
        let call = &agent.harness.calls()[0];
        let id = call.new_session.clone().expect("a new session ID");
        assert_eq!(id.len(), 36);
        assert_eq!(&id[14..15], "4");
        assert!(call.persist, "the viewer needs the session file");
        assert_eq!(
            link.lock().unwrap().as_deref(),
            Some(format!("[🔍 sessie](https://agents.example/sessions/{id})").as_str())
        );
    }

    #[tokio::test]
    async fn call_links_to_the_page_on_this_agent() {
        for (toml, want) in [
            (
                "name = \"nixos\"\ncall = \"https://call.example/\"\n",
                Some("[📞 bel](https://call.example/#nixos)"),
            ),
            ("call = \"https://call.example\"\n", None),
        ] {
            let tmp = tempfile::tempdir().unwrap();
            let agent = Agent::new(Fake::default(), tmp.path().to_owned());
            let r = room("!a:example.org");
            let dir = tmp.path().join(r.as_str());
            std::fs::create_dir_all(&dir).unwrap();
            std::fs::write(dir.join("room.toml"), toml).unwrap();
            let link = Link::default();
            let said = [Said::new("Kas", "hi")];
            agent.reply_with(&r, None, &said, &[], None, &link).await;
            assert_eq!(link.lock().unwrap().as_deref(), want);

            // Next to the session's link, in one line.
            std::fs::write(
                dir.join("room.toml"),
                format!("{toml}trace = \"https://agents.example\"\n"),
            )
            .unwrap();
            agent.reply_with(&r, None, &said, &[], None, &link).await;
            let got = link.lock().unwrap().clone().unwrap();
            assert!(got.starts_with("[🔍 sessie]("), "{got}");
            match want {
                Some(w) => assert!(got.ends_with(&format!(") · {w}")), "{got}"),
                None => assert!(!got.contains('📞'), "{got}"),
            }
        }
    }

    #[tokio::test]
    async fn no_trace_no_link() {
        let tmp = tempfile::tempdir().unwrap();
        let agent = Agent::new(Fake::default(), tmp.path().to_owned());
        let link = Link::default();
        agent
            .reply_with(
                &room("!a:example.org"),
                None,
                &[Said::new("Kas", "hi")],
                &[],
                None,
                &link,
            )
            .await;
        let call = &agent.harness.calls()[0];
        assert_eq!(call.new_session, None);
        assert!(!call.persist);
        assert!(link.lock().unwrap().is_none());
    }

    #[test]
    fn a_new_session_id_is_passed_unless_one_is_resumed() {
        let profile = Profile::default();
        let mut run = Run {
            profile: &profile,
            system_prompt: "s",
            workdir: Path::new("/"),
            input: "x",
            session: None,
            new_session: Some("u-1"),
            persist: true,
            mcp_config: None,
        };
        let files = Files::create(&ClaudeCode::new("claude".into()), &run).unwrap();
        let args = ClaudeCode::args(&run, &files);
        let at = args.iter().position(|a| a == "--session-id").unwrap();
        assert_eq!(args[at + 1], "u-1");
        run.session = Some("old");
        let args = ClaudeCode::args(&run, &files);
        assert!(!args.contains(&"--session-id".to_owned()));
        assert!(args.contains(&"--resume".to_owned()));
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn threads_of_one_room_run_concurrently() {
        let tmp = tempfile::tempdir().unwrap();
        let agent = Arc::new(Agent::new(
            Fake {
                sleepy: true,
                ..Default::default()
            },
            tmp.path().to_owned(),
        ));
        let r = room("!a:example.org");
        let a = {
            let (agent, r) = (agent.clone(), r.clone());
            tokio::spawn(async move { agent.reply(&r, Some("$a"), "Kas", "150", &[]).await })
        };
        tokio::time::sleep(Duration::from_millis(20)).await;
        let b = {
            let (agent, r) = (agent.clone(), r.clone());
            tokio::spawn(async move { agent.reply(&r, Some("$b"), "Kas", "10", &[]).await })
        };
        a.await.unwrap();
        b.await.unwrap();
        let log = agent.harness.log.lock().unwrap().clone();
        assert_eq!(log, ["start 150", "start 10", "end 10", "end 150"]);
    }

    #[tokio::test]
    async fn harness_error_becomes_error_reply() {
        let tmp = tempfile::tempdir().unwrap();
        let agent = Agent::new(Fake::failing(1), tmp.path().to_owned());
        let reply = agent
            .reply(&room("!a:example.org"), None, "Kas", "x", &[])
            .await;
        assert_eq!(reply, "_Agent error: fail 0_");
    }

    #[tokio::test]
    async fn breaker_opens_after_three_failures_and_skips_harness() {
        let tmp = tempfile::tempdir().unwrap();
        let agent = Agent::new(Fake::failing(3), tmp.path().to_owned());
        let r = room("!a:example.org");
        for _ in 0..3 {
            assert!(
                agent
                    .reply(&r, None, "Kas", "x", &[])
                    .await
                    .starts_with("_Agent error")
            );
        }
        let reply = agent.reply(&r, None, "Kas", "x", &[]).await;
        assert_eq!(
            reply,
            "_Agent paused after repeated failures; trying again in 5 min._"
        );
        assert_eq!(agent.harness.calls().len(), 3);
        // The breaker is shared: other rooms are paused too.
        let other = agent
            .reply(&room("!b:example.org"), None, "Kas", "x", &[])
            .await;
        assert!(other.contains("paused"), "{other}");
        assert_eq!(agent.harness.calls().len(), 3);
    }

    #[tokio::test]
    async fn success_resets_the_failure_count() {
        let tmp = tempfile::tempdir().unwrap();
        let fake = Fake::default();
        {
            let mut results = fake.results.lock().unwrap();
            results.push_back(Err(anyhow!("a")));
            results.push_back(Err(anyhow!("b")));
            results.push_back(Ok("fine".into()));
            results.push_back(Err(anyhow!("c")));
            results.push_back(Err(anyhow!("d")));
        }
        let agent = Agent::new(fake, tmp.path().to_owned());
        let r = room("!a:example.org");
        let mut replies = Vec::new();
        for _ in 0..6 {
            replies.push(agent.reply(&r, None, "Kas", "x", &[]).await);
        }
        assert_eq!(replies[2], "fine");
        // Two failures after the success do not open the breaker: call 6 runs.
        assert_eq!(replies[5], "ok");
        assert_eq!(agent.harness.calls().len(), 6);
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn replies_in_one_conversation_are_serialized_in_arrival_order() {
        let tmp = tempfile::tempdir().unwrap();
        let agent = Arc::new(Agent::new(
            Fake {
                sleepy: true,
                ..Default::default()
            },
            tmp.path().to_owned(),
        ));
        let r = room("!a:example.org");
        let mut tasks = Vec::new();
        // Long first, short later: without the room lock they would overlap.
        for ms in ["150", "50", "0"] {
            let (agent, r) = (agent.clone(), r.clone());
            tasks.push(tokio::spawn(async move {
                agent.reply(&r, None, "Kas", ms, &[]).await
            }));
            tokio::time::sleep(Duration::from_millis(20)).await;
        }
        for t in tasks {
            assert_eq!(t.await.unwrap(), "ok");
        }
        let log = agent.harness.log.lock().unwrap().clone();
        assert_eq!(
            log,
            [
                "start 150",
                "end 150",
                "start 50",
                "end 50",
                "start 0",
                "end 0"
            ]
        );
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn different_rooms_run_concurrently() {
        let tmp = tempfile::tempdir().unwrap();
        let agent = Arc::new(Agent::new(
            Fake {
                sleepy: true,
                ..Default::default()
            },
            tmp.path().to_owned(),
        ));
        let a = {
            let agent = agent.clone();
            tokio::spawn(async move {
                agent
                    .reply(&room("!a:example.org"), None, "Kas", "150", &[])
                    .await
            })
        };
        tokio::time::sleep(Duration::from_millis(20)).await;
        let b = {
            let agent = agent.clone();
            tokio::spawn(async move {
                agent
                    .reply(&room("!b:example.org"), None, "Kas", "10", &[])
                    .await
            })
        };
        a.await.unwrap();
        b.await.unwrap();
        let log = agent.harness.log.lock().unwrap().clone();
        assert_eq!(log, ["start 150", "start 10", "end 10", "end 150"]);
    }

    // ---- sessions: main timeline, threads, !new ----

    fn resume_room(rooms: &Path, id: &str) {
        let dir = rooms.join(id);
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(dir.join("room.toml"), "resume = true\n").unwrap();
    }

    #[tokio::test]
    async fn mention_rooms_wake_on_a_name_a_mention_or_their_own_thread() {
        let tmp = tempfile::tempdir().unwrap();
        let agent = Agent::new(Fake::default(), tmp.path().to_owned());
        let r = room("!m:example.org");
        let dir = tmp.path().join("!m:example.org");
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(
            dir.join("room.toml"),
            "trigger = \"mention\"\nnames = [\"Melchior\"]\n",
        )
        .unwrap();
        assert!(!agent.wakes(&r, None, "we moeten Lampje kopen", false).await);
        assert!(
            agent
                .wakes(&r, None, "melchior, wat denk jij?", false)
                .await
        );
        assert!(agent.wakes(&r, None, "Vraag het @Melchior.", false).await);
        assert!(!agent.wakes(&r, None, "Melchiors boek", false).await);
        assert!(agent.wakes(&r, None, "agent: hoi", true).await);
        assert!(!agent.wakes(&r, Some("$t"), "en nu?", false).await);
        agent.record(&r, Some("$t"), "agent", "hier").await.unwrap();
        assert!(agent.wakes(&r, Some("$t"), "en nu?", false).await);
        assert!(!agent.wakes(&r, Some("$u"), "en nu?", false).await);

        let s = room("!s:example.org");
        let dir = tmp.path().join("!s:example.org");
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(dir.join("room.toml"), "trigger = \"schedule\"\n").unwrap();
        assert!(!agent.wakes(&s, None, "melchior", true).await);
        assert!(
            agent
                .wakes(&room("!none:example.org"), None, "x", false)
                .await
        );
    }

    #[tokio::test]
    async fn starts_threads_only_when_the_profile_says_so() {
        let tmp = tempfile::tempdir().unwrap();
        let agent = Agent::new(Fake::default(), tmp.path().to_owned());
        for (id, toml) in [
            ("!on:example.org", Some("threads = true\n")),
            ("!off:example.org", Some("resume = true\n")),
            ("!broken:example.org", Some("threads = \"yes\"\n")),
            ("!none:example.org", None),
        ] {
            if let Some(toml) = toml {
                let dir = tmp.path().join(id);
                std::fs::create_dir_all(&dir).unwrap();
                std::fs::write(dir.join("room.toml"), toml).unwrap();
            }
        }
        assert!(agent.starts_threads(&room("!on:example.org")).await);
        assert!(!agent.starts_threads(&room("!off:example.org")).await);
        assert!(!agent.starts_threads(&room("!broken:example.org")).await);
        assert!(!agent.starts_threads(&room("!none:example.org")).await);
    }

    #[tokio::test]
    async fn main_timeline_and_threads_keep_separate_sessions() {
        let tmp = tempfile::tempdir().unwrap();
        resume_room(tmp.path(), "!a:example.org");
        let agent = Agent::new(Fake::default(), tmp.path().to_owned());
        let r = room("!a:example.org");

        agent.reply(&r, None, "Kas", "one", &[]).await; // main: new -> sess-1
        agent.reply(&r, Some("$t1"), "Kas", "two", &[]).await; // thread: new -> sess-2
        agent.reply(&r, None, "Kas", "three", &[]).await; // main resumes sess-1
        agent.reply(&r, Some("$t1"), "Kas", "four", &[]).await; // thread resumes sess-2

        let sessions: Vec<_> = agent
            .harness
            .calls()
            .into_iter()
            .map(|c| c.session)
            .collect();
        assert_eq!(
            sessions,
            [None, None, Some("sess-1".into()), Some("sess-2".into())]
        );
        let dir = tmp.path().join("!a:example.org");
        assert!(dir.join("session").exists());
        assert!(dir.join("threads").join("$t1.session").exists());
    }

    #[tokio::test]
    async fn reset_clears_only_that_session() {
        let tmp = tempfile::tempdir().unwrap();
        resume_room(tmp.path(), "!a:example.org");
        let agent = Agent::new(Fake::default(), tmp.path().to_owned());
        let r = room("!a:example.org");
        agent.reply(&r, None, "Kas", "one", &[]).await;
        agent.reply(&r, Some("$t1"), "Kas", "two", &[]).await;

        assert!(agent.reset(&r, None).await.unwrap().is_some());
        assert!(agent.reset(&r, None).await.unwrap().is_none()); // nothing left to clear
        agent.reply(&r, None, "Kas", "fresh", &[]).await;
        agent.reply(&r, Some("$t1"), "Kas", "still", &[]).await;

        let calls = agent.harness.calls();
        assert_eq!(calls[2].session, None); // main started over
        assert_eq!(calls[3].session.as_deref(), Some("sess-2")); // thread kept
    }

    #[tokio::test]
    async fn reset_reports_the_message_count() {
        let tmp = tempfile::tempdir().unwrap();
        resume_room(tmp.path(), "!a:example.org");
        let agent = Agent::new(Fake::default(), tmp.path().to_owned());
        let r = room("!a:example.org");
        for body in ["one", "two", "three"] {
            agent.reply(&r, None, "Kas", body, &[]).await;
        }
        let cleared = agent.reset(&r, None).await.unwrap().unwrap();
        assert_eq!(cleared.messages, Some(3));
    }

    #[tokio::test]
    async fn legacy_session_file_resumes_with_unknown_count() {
        let tmp = tempfile::tempdir().unwrap();
        resume_room(tmp.path(), "!a:example.org");
        let dir = tmp.path().join("!a:example.org");
        std::fs::write(dir.join("session"), "old-id").unwrap();
        let agent = Agent::new(Fake::default(), tmp.path().to_owned());
        let r = room("!a:example.org");
        agent.reply(&r, None, "Kas", "hi", &[]).await;
        assert_eq!(agent.harness.calls()[0].session.as_deref(), Some("old-id"));
        let cleared = agent.reset(&r, None).await.unwrap().unwrap();
        assert_eq!(cleared.messages, None);
    }

    #[tokio::test]
    async fn thread_ids_cannot_escape_the_room_folder() {
        let tmp = tempfile::tempdir().unwrap();
        resume_room(tmp.path(), "!a:example.org");
        let agent = Agent::new(Fake::default(), tmp.path().to_owned());
        let reply = agent
            .reply(&room("!a:example.org"), Some("$../../x"), "Kas", "hi", &[])
            .await;
        assert!(reply.starts_with("_Agent error"), "{reply}");
        assert!(
            agent
                .reset(&room("!a:example.org"), Some("a/b"))
                .await
                .is_err()
        );
    }

    #[tokio::test]
    async fn transcript_appends_json_lines() {
        let tmp = tempfile::tempdir().unwrap();
        let agent = Agent::new(Fake::default(), tmp.path().join("rooms"));
        let r = room("!a:example.org");
        agent.record(&r, None, "@kas:x", "hi").await.unwrap();
        agent
            .record(&r, Some("$t"), "agent", "hello\nthere")
            .await
            .unwrap();
        let text =
            std::fs::read_to_string(tmp.path().join("rooms/!a:example.org/transcript.jsonl"))
                .unwrap();
        let lines: Vec<serde_json::Value> = text
            .lines()
            .map(|l| serde_json::from_str(l).unwrap())
            .collect();
        assert_eq!(lines.len(), 2);
        assert_eq!(lines[0]["sender"], "@kas:x");
        assert!(lines[0]["thread"].is_null());
        assert_eq!(lines[1]["thread"], "$t");
        assert_eq!(lines[1]["body"], "hello\nthere");
    }

    // ---- context modes ----

    fn room_toml(rooms: &Path, id: &str, toml: &str) {
        let dir = rooms.join(id);
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(dir.join("room.toml"), toml).unwrap();
    }

    /// A message as main.rs handles it: recorded first, then answered.
    async fn say(agent: &Agent<Fake>, r: &RoomId, body: &str) -> String {
        agent.record(r, None, "@kas:x", body).await.unwrap();
        let answer = agent.reply(r, None, "Kas", body, &[]).await;
        agent.record(r, None, "agent", &answer).await.unwrap();
        agent.reflect(r).await;
        answer
    }

    #[tokio::test]
    async fn mode_comes_from_command_then_profile_then_resume() {
        let tmp = tempfile::tempdir().unwrap();
        let agent = Agent::new(Fake::default(), tmp.path().to_owned());
        let r = room("!a:example.org");
        let status = agent.context(&r, None).await.unwrap();
        assert!(
            status.starts_with("Context: **fresh** (the default)."),
            "{status}"
        );

        room_toml(tmp.path(), r.as_str(), "resume = true\n");
        let status = agent.context(&r, None).await.unwrap();
        assert!(
            status.starts_with("Context: **session** (the default)."),
            "{status}"
        );

        room_toml(
            tmp.path(),
            r.as_str(),
            "resume = true\ncontext = \"window 4\"\n",
        );
        let status = agent.context(&r, None).await.unwrap();
        assert!(
            status.starts_with("Context: **window 4** (from room.toml)."),
            "{status}"
        );

        let set = agent.context(&r, Some("digest 3")).await.unwrap();
        assert!(set.starts_with("Context is now **digest 3**"), "{set}");
        let status = agent.context(&r, None).await.unwrap();
        assert!(
            status.starts_with("Context: **digest 3** (set with `!context`)."),
            "{status}"
        );
        assert!(status.contains("No notes yet."), "{status}");

        let back = agent.context(&r, Some("default")).await.unwrap();
        assert!(back.contains("**window 4**"), "{back}");
        assert!(agent.context(&r, Some("bogus")).await.is_err());
        assert!(
            agent
                .context(&r, None)
                .await
                .unwrap()
                .contains("**window 4**")
        );
    }

    #[tokio::test]
    async fn switching_away_from_session_runs_fresh_and_back_resumes() {
        let tmp = tempfile::tempdir().unwrap();
        resume_room(tmp.path(), "!a:example.org");
        let agent = Agent::new(Fake::default(), tmp.path().to_owned());
        let r = room("!a:example.org");
        say(&agent, &r, "one").await; // session sess-1
        agent.context(&r, Some("fresh")).await.unwrap();
        say(&agent, &r, "two").await;
        agent.context(&r, Some("session")).await.unwrap();
        say(&agent, &r, "three").await;

        let calls = agent.harness.calls();
        let got: Vec<_> = calls
            .iter()
            .map(|c| (c.session.clone(), c.persist))
            .collect();
        assert_eq!(
            got,
            [(None, true), (None, false), (Some("sess-1".into()), true)]
        );
        assert_eq!(calls[1].input, "[Kas] two");
    }

    #[tokio::test]
    async fn window_mode_quotes_recent_messages() {
        let tmp = tempfile::tempdir().unwrap();
        room_toml(tmp.path(), "!a:example.org", "context = \"window 2\"\n");
        let agent = Agent::new(Fake::default(), tmp.path().to_owned());
        let r = room("!a:example.org");
        say(&agent, &r, "first").await;
        say(&agent, &r, "second").await;

        let calls = agent.harness.calls();
        assert_eq!(calls[0].input, "[Kas] first"); // nothing before it
        let input = &calls[1].input;
        assert!(input.contains("[kas] first\n\n[agent] ok"), "{input}");
        assert!(
            input.ends_with("</recent-messages>\n\n[Kas] second"),
            "{input}"
        );
        assert!(calls.iter().all(|c| c.session.is_none() && !c.persist));
    }

    #[tokio::test]
    async fn digest_mode_keeps_notes_after_each_reply() {
        let tmp = tempfile::tempdir().unwrap();
        room_toml(tmp.path(), "!a:example.org", "context = \"digest 1\"\n");
        let fake = Fake::default();
        {
            let mut results = fake.results.lock().unwrap();
            results.push_back(Ok("hello".into())); // reply to "hi"
            results.push_back(Ok("- Kas said hi".into())); // digest
            results.push_back(Ok("fine".into())); // reply to "again"
            results.push_back(Ok("- Kas said hi twice".into())); // digest
        }
        let agent = Agent::new(fake, tmp.path().to_owned());
        let r = room("!a:example.org");
        assert_eq!(say(&agent, &r, "hi").await, "hello");
        let dir = tmp.path().join("!a:example.org");
        assert_eq!(
            std::fs::read_to_string(dir.join("MEMORY.md")).unwrap(),
            "- Kas said hi\n"
        );
        say(&agent, &r, "again").await;

        let calls = agent.harness.calls();
        assert_eq!(calls.len(), 4); // reply, digest, reply, digest
        assert_eq!(calls[1].system_prompt, memory::DIGEST_SYSTEM_PROMPT);
        assert!(
            calls[1].input.contains("[Kas] hi\n\n[agent] hello"),
            "{}",
            calls[1].input
        );
        let input = &calls[2].input;
        assert!(input.contains("<room-memory>"), "{input}");
        assert!(input.contains("- Kas said hi"), "{input}");
        assert!(input.contains("[agent] hello"), "{input}");
        assert!(!input.contains("[kas] hi"), "window is 1: {input}");
        assert!(
            agent
                .context(&r, None)
                .await
                .unwrap()
                .contains("- Kas said hi twice")
        );
    }

    #[tokio::test]
    async fn layered_mode_summarises_past_days_and_quotes_the_thread() {
        let tmp = tempfile::tempdir().unwrap();
        let id = "!a:example.org";
        let vault = tmp.path().join("vault");
        room_toml(
            tmp.path(),
            id,
            &format!(
                "context = \"layered 5\"\nname = \"garden\"\nsummaries = {:?}\n",
                vault.display().to_string()
            ),
        );
        let dir = tmp.path().join(id);
        // Two messages from three days ago; the transcript is chronological.
        let old = now() - 3 * 86_400;
        let lines: String = [("@kas:x", "plan the garden"), ("agent", "dig first")]
            .iter()
            .map(|(s, b)| {
                serde_json::json!({"ts": old, "sender": s, "thread": null, "body": b}).to_string()
                    + "\n"
            })
            .collect();
        std::fs::write(dir.join("transcript.jsonl"), lines).unwrap();

        let fake = Fake::default();
        {
            let mut results = fake.results.lock().unwrap();
            results.push_back(Ok("thread answer".into())); // reply
            results.push_back(Ok("- garden planned".into())); // day summary
        }
        let agent = Agent::new(fake, tmp.path().to_owned());
        let r = room(id);
        agent
            .record(&r, Some("$t"), "@kas:x", "and now?")
            .await
            .unwrap();
        let answer = agent.reply(&r, Some("$t"), "Kas", "and now?", &[]).await;
        assert_eq!(answer, "thread answer");
        agent
            .record(&r, Some("$t"), "agent", &answer)
            .await
            .unwrap();
        agent.reflect(&r).await;

        let calls = agent.harness.calls();
        assert!(!calls[0].persist);
        let input = &calls[0].input;
        assert!(input.contains("(not summarised yet)"), "{input}");
        assert!(input.contains("transcript.jsonl"), "{input}");
        assert!(
            input.contains("[kas] plan the garden\n\n[agent] dig first"),
            "{input}"
        );
        assert!(input.ends_with("[Kas] and now?"), "{input}");
        assert_eq!(calls[1].system_prompt, layered::DAY_PROMPT);
        assert!(calls[1].input.contains("[kas] plan the garden"));
        assert_eq!(calls.len(), 2);
        let day = layered::date(layered::day_of(old));
        let note = std::fs::read_to_string(vault.join(format!("garden {day}.md"))).unwrap();
        assert!(note.starts_with("---\ntype: room-summary\n"), "{note}");
        assert!(note.ends_with("---\n\n- garden planned\n"), "{note}");

        // The next message reads the summary and quotes the thread.
        agent
            .record(&r, Some("$t"), "@kas:x", "more")
            .await
            .unwrap();
        agent.reply(&r, Some("$t"), "Kas", "more", &[]).await;
        let input = &agent.harness.calls()[2].input;
        assert!(input.contains("- garden planned"), "{input}");
        assert!(
            input.contains("so far:\n\n[kas] and now?\n\n[agent] thread answer\n</this-thread>"),
            "{input}"
        );
    }

    #[tokio::test]
    async fn failed_reply_is_not_digested() {
        let tmp = tempfile::tempdir().unwrap();
        room_toml(tmp.path(), "!a:example.org", "context = \"digest\"\n");
        let agent = Agent::new(Fake::failing(1), tmp.path().to_owned());
        let r = room("!a:example.org");
        assert!(say(&agent, &r, "hi").await.starts_with("_Agent error"));
        assert_eq!(agent.harness.calls().len(), 1);
        assert!(!tmp.path().join("!a:example.org/MEMORY.md").exists());
    }

    #[tokio::test]
    async fn restart_request_is_consumed_once() {
        let tmp = tempfile::tempdir().unwrap();
        let agent = Agent::new(Fake::default(), tmp.path().join("rooms"));
        assert!(!agent.take_restart_request());
        std::fs::write(tmp.path().join("restart"), "").unwrap();
        assert!(agent.take_restart_request());
        assert!(!agent.take_restart_request());
    }
}
