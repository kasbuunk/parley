//! Voice messages: an `m.audio` event is saved in the room's folder and
//! turned into text by an outside transcriber, then handled like a text
//! message (`🎤 <text>`).
//!
//! The transcriber is `parley-transcribe <file>` (faster-whisper, built
//! next to `parley` by the flake): it prints the text on stdout, a line per
//! stretch of speech as soon as it is heard. Set `PARLEY_TRANSCRIBE` to use
//! another program.
//!
//! A long clip takes minutes, so nothing waits in silence: the message gets
//! a 👂 at once, the text so far is kept in a file next to the audio, and
//! the transcript gets a line ([`pending`]) naming that file, so a turn
//! that runs meanwhile ("quick please") knows of the clip and reads along.

use std::{
    path::{Path, PathBuf},
    time::Duration,
};

use anyhow::{Context, Result, bail};
use serde::Deserialize;
use tokio::io::{AsyncBufReadExt, AsyncReadExt, AsyncWriteExt, BufReader};

/// What a room does with voice messages (`voice` in room.toml).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Voice {
    /// Transcribe, and show the transcript as a reply to the voice message,
    /// so its sender sees what was heard.
    #[default]
    Reply,
    /// Transcribe without showing it; the agent still gets the text.
    Quiet,
    /// Ignore voice messages.
    Off,
}

/// How long the transcriber may go without printing anything. Not a limit
/// on the whole: a long clip on a busy machine may take a while.
pub const TIMEOUT: Duration = Duration::from_secs(600);

/// Clips shorter than this get no [`pending`] line.
const SHORT: Duration = Duration::from_secs(20);

/// The transcriber to run: `PARLEY_TRANSCRIBE`, or `parley-transcribe`
/// next to this executable (as started: the flake's `bin/` holds symlinks
/// into two packages, so the resolved path would miss it), or on PATH.
pub fn transcriber() -> PathBuf {
    if let Some(p) = std::env::var_os("PARLEY_TRANSCRIBE") {
        return PathBuf::from(p);
    }
    sibling("parley-transcribe")
}

/// The program `name` next to this executable, or else on PATH.
pub fn sibling(name: &str) -> PathBuf {
    let started = std::env::args_os().next().map(PathBuf::from);
    [started, std::env::current_exe().ok()]
        .into_iter()
        .flatten()
        .filter_map(|exe| exe.parent().map(|d| d.join(name)))
        .find(|p| p.is_absolute() && p.exists())
        .unwrap_or_else(|| PathBuf::from(name))
}

/// The text `program` hears in the audio file `file`. What it has heard so
/// far is appended to `partial`. `silence`: see [`TIMEOUT`].
pub async fn transcribe(
    program: &Path,
    file: &Path,
    partial: &Path,
    silence: Duration,
) -> Result<String> {
    let mut so_far = tokio::fs::File::create(partial)
        .await
        .with_context(|| format!("could not write {}", partial.display()))?;
    let mut child = tokio::process::Command::new(program)
        .arg(file)
        .stdin(std::process::Stdio::null())
        .stdout(std::process::Stdio::piped())
        .stderr(std::process::Stdio::piped())
        .kill_on_drop(true)
        .spawn()
        .with_context(|| format!("could not start {}", program.display()))?;
    let stdout = child.stdout.take().context("no stdout")?;
    let mut stderr = child.stderr.take().context("no stderr")?;
    // Read alongside, so a chatty program cannot block on a full pipe.
    let errors = tokio::spawn(async move {
        let mut buf = Vec::new();
        let _ = stderr.read_to_end(&mut buf).await;
        buf
    });
    let slow = || format!("transcriber was silent for over {}s", silence.as_secs());
    let mut lines = BufReader::new(stdout).lines();
    let mut heard: Vec<String> = Vec::new();
    while let Some(line) = tokio::time::timeout(silence, lines.next_line())
        .await
        .with_context(slow)??
    {
        let line = line.trim();
        if line.is_empty() {
            continue;
        }
        so_far.write_all(format!("{line}\n").as_bytes()).await?;
        so_far.flush().await?;
        heard.push(line.to_owned());
    }
    let status = tokio::time::timeout(silence, child.wait())
        .await
        .with_context(slow)??;
    if !status.success() {
        let err = errors.await.unwrap_or_default();
        let err = String::from_utf8_lossy(&err);
        let tail: Vec<&str> = err.lines().rev().take(3).collect();
        let tail: Vec<&str> = tail.into_iter().rev().collect();
        bail!("transcriber failed ({status}): {}", tail.join(" / "));
    }
    Ok(heard.join(" "))
}

/// The transcript line for a clip of `duration` that is being transcribed,
/// with the text so far in `partial`; none for a short clip.
pub fn pending(duration: Option<Duration>, partial: &Path) -> Option<String> {
    let long = match duration {
        Some(d) if d < SHORT => return None,
        Some(d) => format!(" van {}:{:02}", d.as_secs() / 60, d.as_secs() % 60),
        None => String::new(),
    };
    Some(format!(
        "🎤 _[spraakbericht{long}: parley schrijft dit nu uit en geeft het daarna door; \
         doe dat niet zelf ook, dat vertraagt het. De tekst tot nu toe staat in `{}`]_",
        partial.display()
    ))
}

/// The file extension for audio of `mimetype` (or named `filename`).
pub fn extension(mimetype: Option<&str>, filename: &str) -> String {
    let by_mime = match mimetype.map(|m| m.split(';').next().unwrap_or(m).trim()) {
        Some("audio/ogg" | "audio/opus") => Some("ogg"),
        Some("audio/mp4" | "audio/m4a" | "audio/x-m4a" | "audio/aac") => Some("m4a"),
        Some("audio/mpeg" | "audio/mp3") => Some("mp3"),
        Some("audio/webm") => Some("webm"),
        Some("audio/wav" | "audio/x-wav" | "audio/wave") => Some("wav"),
        _ => None,
    };
    if let Some(e) = by_mime {
        return e.to_owned();
    }
    match Path::new(filename).extension().and_then(|e| e.to_str()) {
        Some(e)
            if !e.is_empty() && e.len() <= 5 && e.chars().all(|c| c.is_ascii_alphanumeric()) =>
        {
            e.to_ascii_lowercase()
        }
        _ => "audio".to_owned(),
    }
}

/// The message body for a transcript.
pub fn heard(text: &str) -> String {
    let text = text.trim();
    if text.is_empty() {
        "🎤 _(niets verstaan)_".to_owned()
    } else {
        format!("🎤 {text}")
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::os::unix::fs::PermissionsExt;

    fn script(dir: &Path, body: &str) -> PathBuf {
        let path = dir.join("transcribe");
        std::fs::write(&path, format!("#!/bin/sh\n{body}\n")).unwrap();
        std::fs::set_permissions(&path, std::fs::Permissions::from_mode(0o755)).unwrap();
        path
    }

    #[tokio::test]
    async fn transcribes_what_the_program_prints() {
        let dir = tempfile::tempdir().unwrap();
        let prog = script(dir.path(), r#"echo "  hallo $1  ""#);
        let text = transcribe(
            &prog,
            Path::new("x.ogg"),
            &dir.path().join("x.txt"),
            TIMEOUT,
        )
        .await
        .unwrap();
        assert_eq!(text, "hallo x.ogg");
    }

    #[tokio::test]
    async fn a_failing_program_is_an_error_with_its_stderr() {
        let dir = tempfile::tempdir().unwrap();
        let prog = script(dir.path(), "echo 'no model' >&2; exit 3");
        let err = transcribe(
            &prog,
            Path::new("x.ogg"),
            &dir.path().join("x.txt"),
            TIMEOUT,
        )
        .await
        .unwrap_err();
        assert!(err.to_string().contains("no model"), "{err}");
    }

    #[tokio::test]
    async fn a_slow_program_times_out() {
        let dir = tempfile::tempdir().unwrap();
        let prog = script(dir.path(), "sleep 5");
        let err = transcribe(
            &prog,
            Path::new("x.ogg"),
            &dir.path().join("x.txt"),
            Duration::from_millis(100),
        )
        .await
        .unwrap_err();
        assert!(err.to_string().contains("silent for over"), "{err}");
    }

    #[tokio::test]
    async fn the_text_so_far_can_be_read_while_it_runs() {
        let dir = tempfile::tempdir().unwrap();
        let go = dir.path().join("go");
        let prog = script(
            dir.path(),
            &format!(
                "echo un; while [ ! -e {} ]; do sleep 0.02; done; echo deux",
                go.display()
            ),
        );
        let partial = dir.path().join("x.txt");
        let run = tokio::spawn({
            let partial = partial.clone();
            async move { transcribe(&prog, Path::new("x.ogg"), &partial, TIMEOUT).await }
        });
        tokio::time::timeout(Duration::from_secs(10), async {
            while std::fs::read_to_string(&partial).unwrap_or_default() != "un\n" {
                tokio::time::sleep(Duration::from_millis(10)).await;
            }
        })
        .await
        .expect("the first line shows up before the end");
        std::fs::write(&go, "").unwrap();
        assert_eq!(run.await.unwrap().unwrap(), "un deux");
        assert_eq!(std::fs::read_to_string(&partial).unwrap(), "un\ndeux\n");
    }

    #[test]
    fn only_a_long_clip_is_announced() {
        let file = Path::new("/m/x.txt");
        assert_eq!(pending(Some(Duration::from_secs(5)), file), None);
        let line = pending(Some(Duration::from_secs(185)), file).unwrap();
        assert!(
            line.contains("van 3:05") && line.contains("`/m/x.txt`"),
            "{line}"
        );
        assert!(pending(None, file).unwrap().contains("spraakbericht:"));
    }

    #[test]
    fn extensions_come_from_the_mimetype_then_the_name() {
        assert_eq!(extension(Some("audio/ogg; codecs=opus"), "x"), "ogg");
        assert_eq!(extension(Some("audio/mp4"), "Voice.m4a"), "m4a");
        assert_eq!(extension(None, "Voice message.OGG"), "ogg");
        assert_eq!(extension(Some("audio/strange"), "../../x"), "audio");
    }

    #[test]
    fn an_empty_transcript_says_so() {
        assert_eq!(heard(" hoi "), "🎤 hoi");
        assert_eq!(heard(""), "🎤 _(niets verstaan)_");
    }
}
