//! Attachments: images, videos and other files people send. Parley saves
//! each one (decrypted) to the room's `media/<event id>.<ext>` and hands
//! the agent a text message naming the file, so a run with file tools can
//! look at it (Claude Code's Read shows an image to the model).

use std::path::Path;

/// What kind of attachment a message carries.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Kind {
    Image,
    Video,
    File,
}

impl Kind {
    fn label(self) -> (&'static str, &'static str) {
        match self {
            Kind::Image => ("🖼️", "afbeelding"),
            Kind::Video => ("🎞️", "video"),
            Kind::File => ("📎", "bestand"),
        }
    }
}

/// The file extension for an attachment of `mimetype` named `filename`.
pub fn extension(mimetype: Option<&str>, filename: &str) -> String {
    let by_mime = match mimetype.map(|m| m.split(';').next().unwrap_or(m).trim()) {
        Some("image/jpeg" | "image/jpg") => Some("jpg"),
        Some("image/png") => Some("png"),
        Some("image/gif") => Some("gif"),
        Some("image/webp") => Some("webp"),
        Some("image/heic") => Some("heic"),
        Some("image/heif") => Some("heif"),
        Some("video/mp4") => Some("mp4"),
        Some("video/quicktime") => Some("mov"),
        Some("video/webm") => Some("webm"),
        Some("application/pdf") => Some("pdf"),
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
        _ => "bin".to_owned(),
    }
}

/// The message body the agent (and the transcript) gets for an attachment
/// saved at `path`, with the sender's `caption` if any.
pub fn body(kind: Kind, filename: &str, path: &Path, caption: Option<&str>) -> String {
    let (icon, word) = kind.label();
    let mut out = format!(
        "{icon} [{word} `{}` bewaard als `{}`]",
        filename.replace('`', "'"),
        path.display()
    );
    if let Some(c) = caption.map(str::trim).filter(|c| !c.is_empty()) {
        out.push('\n');
        out.push_str(c);
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn extension_prefers_the_mimetype() {
        assert_eq!(extension(Some("image/jpeg"), "IMG_1.HEIC"), "jpg");
        assert_eq!(extension(Some("image/png; x=y"), "a"), "png");
    }

    #[test]
    fn extension_falls_back_to_the_name_then_bin() {
        assert_eq!(extension(None, "scan.PDF"), "pdf");
        assert_eq!(extension(Some("application/x-weird"), "noext"), "bin");
        assert_eq!(extension(None, "a.../../etc"), "bin");
    }

    #[test]
    fn body_names_the_file_and_keeps_the_caption() {
        let b = body(
            Kind::Image,
            "IMG_1.jpg",
            Path::new("/r/media/x.jpg"),
            Some(" wat is dit? "),
        );
        assert_eq!(
            b,
            "🖼️ [afbeelding `IMG_1.jpg` bewaard als `/r/media/x.jpg`]\nwat is dit?"
        );
        let b = body(Kind::File, "a`b", Path::new("/m/y.bin"), None);
        assert_eq!(b, "📎 [bestand `a'b` bewaard als `/m/y.bin`]");
    }
}
