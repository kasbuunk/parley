"""parley-transcribe <audio file>: print what is said in it.

parley runs this for a voice message (src/voice.rs). faster-whisper
large-v3-turbo, int8 on the CPU, with its VAD; the same pinned model as
the lab's room-transcribe, loaded offline from PARLEY_WHISPER_MODEL or
~/.local/share/room-audio/hf. Each stretch of speech is printed as soon as
it is heard, so parley can show a long clip's text while it is written out.

The language is detected. Anything but Dutch or English is taken for Dutch
when the clip is short or the detection unsure, since short Dutch clips are
often mistaken for Afrikaans or German; a longer clip that is clearly in
another language (a French doctor) stays in that language.
"""

import glob
import os
import sys

MODEL_GLOB = os.path.expanduser(
    "~/.local/share/room-audio/hf/hub/"
    "models--mobiuslabsgmbh--faster-whisper-large-v3-turbo/snapshots/*"
)


# Seconds of speech and detection probability from which another language
# than Dutch or English is believed.
SURE_SECONDS = 10
SURE_PROBABILITY = 0.8


def believed(language, probability, speech):
    if language in ("nl", "en"):
        return True
    if language == "af":  # In this family always Dutch.
        return False
    return speech >= SURE_SECONDS and probability >= SURE_PROBABILITY


def model_path():
    if os.environ.get("PARLEY_WHISPER_MODEL"):
        return os.environ["PARLEY_WHISPER_MODEL"]
    found = sorted(glob.glob(MODEL_GLOB))
    if not found:
        sys.exit(f"no whisper model at {MODEL_GLOB} (set PARLEY_WHISPER_MODEL)")
    return found[-1]


def main():
    if len(sys.argv) != 2:
        sys.exit("usage: parley-transcribe <audio file>")
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    from faster_whisper import WhisperModel

    threads = int(os.environ.get("PARLEY_WHISPER_THREADS", "8"))
    model = WhisperModel(model_path(), device="cpu", compute_type="int8", cpu_threads=threads)
    opts = dict(vad_filter=True, beam_size=5, condition_on_previous_text=False)
    segments, info = model.transcribe(sys.argv[1], **opts)
    if not believed(info.language, info.language_probability, info.duration_after_vad):
        segments, info = model.transcribe(sys.argv[1], language="nl", **opts)
    for s in segments:
        print(s.text.strip(), flush=True)


if __name__ == "__main__":
    main()
