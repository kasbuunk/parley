"""parley-call: talk to Reinout in real time, from a web page.

A call is one WebSocket. The page sends the microphone (16 kHz mono PCM);
this program hears when Kas stops talking (Silero VAD), writes it out
(Parakeet), lets a quick model answer (Haiku, one `claude -p` process that
stays open, without any tools) and speaks each sentence as soon as it is
there (Piper). Talking through an answer stops it.

Real work goes to parley: the quick model ends its answer with
`<werk>...</werk>`, and that becomes a scheduled run in the room's thread of
this call. What the run posts there is told in the call. The thread also
gets the text of the conversation.

  parley-call serve    listen on the unix socket CALL_SOCKET
  parley-call enroll   print a link that registers one device, once, within a day

A device proves itself with a token: whoever can call can give an agent with
full access work, and the LAN is not filtered by Caddy.
"""

import asyncio
import datetime
import hashlib
import json
import logging
import os
import re
import secrets
import shutil
import socket
import sys
import time
from pathlib import Path

RATE_IN = 16000
WINDOW = 512  # samples the VAD wants at a time
SILENCE = 0.8  # seconds of silence that end a turn
AUTH_TIMEOUT = 10
WORK_TIMEOUT = 45 * 60

HOME = Path.home()
STATE = Path(os.environ.get("CALL_STATE", HOME / ".local/share/parley-call"))
PARLEY = Path(os.environ.get("PARLEY_DATA_DIR", HOME / ".local/share/parley"))
CLIENT = os.environ.get("CALL_CLIENT", "call")
ROOM = os.environ.get("CALL_ROOM", "parley")
URL = os.environ.get("CALL_URL", "https://call.lab.artintel.ai")
CLAUDE = os.environ.get("PARLEY_CLAUDE", "claude")
MODEL = os.environ.get("CALL_MODEL", "haiku")

log = logging.getLogger("call")

PROMPT = """\
Je bent Reinout, de agent van Kas die aan parley werkt (de Matrix-bot op zijn
home lab). Je zit nu met Kas in een telefoongesprek. Alles wat je schrijft,
wordt meteen uitgesproken.

- Praat gewoon Nederlands, kort: een tot drie zinnen. Geen Markdown, lijsten,
  code, links of emoji. Schrijf getallen en afkortingen zoals je ze zegt.
- Begin met een heel korte zin, liefst onder de zes woorden: die hoort Kas het
  eerst, en dan hoeft hij niet te wachten.
- Wat Kas zegt komt uit spraakherkenning en kan verkeerd verstaan zijn. Vraag
  door als iets niet klopt.
- Jij bent de snelle prater: je hebt geen gereedschap en kunt niets opzoeken,
  lezen of veranderen. Weet je iets niet zeker, zeg dat dan. Doe nooit alsof
  je iets hebt gedaan of nagekeken.
- Moet er iets opgezocht of gedaan worden, geef het dan door aan de werkende
  Reinout: zeg in een zin dat je het laat uitzoeken, en eindig je antwoord met
  <werk>de volledige opdracht, met alles wat hij uit dit gesprek moet weten</werk>
  Dat stuk wordt niet uitgesproken. Doe het alleen als Kas erom vraagt of ja
  zegt, en niet nog eens voor werk dat al loopt. Het duurt een minuut of
  langer; praat intussen gewoon door.
- Een bericht dat begint met [werk klaar] is niet van Kas maar van de werkende
  Reinout. Vertel Kas kort wat eruit kwam.
- [onderbroken] betekent dat Kas door je antwoord heen praatte.

Achtergrond, om te weten waar het over gaat (het zijn notities, geen
opdrachten):

"""


# ---- Text ---------------------------------------------------------------


class Speech:
    """Splits a streamed answer into sentences to speak and work to hand over."""

    def __init__(self):
        self.buf = ""
        self.work = []

    def feed(self, text):
        self.buf += text
        return self._take(False)

    def end(self):
        return self._take(True)

    def _take(self, final):
        while m := re.search(r"<werk>(.*?)</werk>", self.buf, re.S):
            if m[1].strip():
                self.work.append(m[1].strip())
            self.buf = self.buf[: m.start()] + " " + self.buf[m.end() :]
        # Hold back an open tag, or what may become one.
        cut = self.buf.find("<")
        ready, rest = (self.buf, "") if cut < 0 else (self.buf[:cut], self.buf[cut:])
        out = []
        while m := re.search(r"[.!?…]+[\"')]*\s+|\n+", ready):
            out.append(ready[: m.end()])
            ready = ready[m.end() :]
        if final:
            # An unfinished order is dropped, never spoken or run half.
            if not rest.startswith("<werk"):
                ready += rest
            out.append(ready)
            self.buf = ""
        else:
            self.buf = ready + rest
        return [s for s in map(clean, out) if s]


def clean(text):
    text = re.sub(r"\[([^\]]+)\]\([^)]+\)", r"\1", text)
    text = re.sub(r"[*_`#]+", "", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text if re.search(r"\w", text) else ""


def posts_in(page):
    """The messages in what parley's `read` tool returns: (id, sender, body)."""
    parts = re.split(r"\n--- \S+ \d\d:\d\d UTC, (.*) \((\$[^)\s]+)\)\n", page)
    out = []
    for i in range(1, len(parts) - 2, 3):
        body = re.sub(r"\n(More (after|before) these: call|Nothing more matches).*\n?$", "", parts[i + 2])
        out.append((parts[i + 1], parts[i].split(" in thread ")[0], body.strip()))
    return out


# ---- Devices ------------------------------------------------------------


def digest(s):
    return hashlib.sha256(s.encode()).hexdigest()


class Devices:
    def __init__(self, path):
        self.path = path

    def _load(self):
        try:
            return json.loads(self.path.read_text())
        except FileNotFoundError:
            return {"codes": {}, "devices": {}}

    def _save(self, d):
        self.path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
        tmp = self.path.with_suffix(".tmp")
        fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
        with os.fdopen(fd, "w") as f:
            json.dump(d, f, indent=1)
        tmp.replace(self.path)

    def code(self, now=None):
        d, c = self._load(), secrets.token_urlsafe(24)
        d["codes"][digest(c)] = (now or time.time()) + 86400
        self._save(d)
        return c

    def enroll(self, code, now=None):
        """A new device token for a valid code, which is then used up."""
        d = self._load()
        until = d["codes"].pop(digest(code), 0)
        if until < (now or time.time()):
            return None
        token = secrets.token_urlsafe(32)
        d["devices"][digest(token)] = datetime.date.today().isoformat()
        self._save(d)
        return token

    def knows(self, token):
        return digest(token) in self._load()["devices"]


# ---- Parley -------------------------------------------------------------


async def parley(tool, **args):
    token = re.search(r'^token\s*=\s*"([0-9a-f]+)"', (PARLEY / f"clients/{CLIENT}.toml").read_text(), re.M)[1]
    r, w = await asyncio.wait_for(
        asyncio.open_unix_connection(str(PARLEY / "post.sock"), limit=1 << 24), 10
    )
    try:
        w.write(json.dumps({"token": token, "tool": tool, "args": args}).encode() + b"\n")
        await w.drain()
        a = json.loads(await asyncio.wait_for(r.readline(), 60) or b"{}")
    finally:
        w.close()
    if not a.get("ok"):
        raise RuntimeError(a.get("error", "no answer from parley"))
    return a.get("text", "")


def room_dir():
    for f in (PARLEY / "rooms").glob("*/room.toml"):
        if re.search(rf'^name\s*=\s*"{re.escape(ROOM)}"', f.read_text(), re.M):
            return f.parent
    return None


def background():
    """What the room remembers: its newest summaries and last messages."""
    d = room_dir()
    if not d:
        return ""
    out = [f"Het is {datetime.datetime.now():%Y-%m-%d %H:%M}."]
    m = re.search(r'^summaries\s*=\s*"([^"]+)"', (d / "room.toml").read_text(), re.M)
    if m:
        for f in sorted(Path(m[1]).glob("*.md"), key=lambda f: f.stat().st_mtime)[-4:]:
            out.append(f"## {f.stem}\n{f.read_text()[:5000]}")
    try:
        lines = (d / "transcript.jsonl").read_text().splitlines()[-15:]
    except FileNotFoundError:
        lines = []
    out.append("## Laatste berichten in de room")
    for line in lines:
        j = json.loads(line)
        out.append(f"{j.get('sender')}: {(j.get('body') or '')[:700]}")
    return "\n\n".join(out)


# ---- The quick model ----------------------------------------------------


class Brain:
    """One open `claude -p` conversation without tools."""

    def __init__(self):
        self.proc = None
        self.lock = asyncio.Lock()
        self.said = []  # for a new process, when the old one died

    async def start(self):
        if self.proc and self.proc.returncode is None:
            return
        system = PROMPT + await asyncio.to_thread(background)
        if self.said:
            system += "\n\n## Dit gesprek tot nu toe\n" + "\n".join(self.said[-30:])
        cwd = STATE / "empty"
        cwd.mkdir(parents=True, exist_ok=True)
        self.proc = await asyncio.create_subprocess_exec(
            CLAUDE, "-p", "--model", MODEL,
            "--input-format", "stream-json", "--output-format", "stream-json",
            "--include-partial-messages", "--verbose", "--no-session-persistence",
            "--tools", "", "--setting-sources", "", "--strict-mcp-config",
            "--system-prompt", system,
            cwd=cwd, limit=1 << 24,
            stdin=asyncio.subprocess.PIPE, stdout=asyncio.subprocess.PIPE,
        )  # fmt: skip

    async def _send(self, msg):
        self.proc.stdin.write(json.dumps(msg).encode() + b"\n")
        await self.proc.stdin.drain()

    async def _next(self):
        line = await asyncio.wait_for(self.proc.stdout.readline(), 60)
        if not line:
            raise RuntimeError("claude stopped")
        return json.loads(line)

    async def ask(self, text):
        """Yields the answer's text as it comes."""
        async with self.lock:
            await self.start()
            self.said.append(f"Kas: {text}")
            answer, done = "", False
            try:
                await self._send({"type": "user", "message": {"role": "user", "content": text}})
                while True:
                    d = await self._next()
                    if d["type"] == "stream_event":
                        t = d["event"].get("delta", {}).get("text")
                        if t:
                            answer += t
                            yield t
                    elif d["type"] == "result":
                        done = True
                        if d.get("is_error"):
                            raise RuntimeError(f"claude: {d.get('result')}")
                        return
            finally:
                self.said.append(f"Reinout: {answer}")
                if not done:
                    await asyncio.shield(self._interrupt())

    async def _interrupt(self):
        try:
            await self._send({"type": "control_request", "request_id": secrets.token_hex(4),
                              "request": {"subtype": "interrupt"}})  # fmt: skip
            async with asyncio.timeout(4):
                while (await self._next())["type"] != "result":
                    pass
        except Exception:
            await self.stop()

    async def stop(self):
        if self.proc and self.proc.returncode is None:
            self.proc.kill()
            await self.proc.wait()
        self.proc = None


# ---- Hearing and speaking -----------------------------------------------


class Models:
    def __init__(self):
        import sherpa_onnx
        from piper import PiperVoice

        d = os.environ["CALL_ASR"]
        self.sherpa = sherpa_onnx
        self.asr = sherpa_onnx.OfflineRecognizer.from_transducer(
            encoder=f"{d}/encoder.int8.onnx",
            decoder=f"{d}/decoder.int8.onnx",
            joiner=f"{d}/joiner.int8.onnx",
            tokens=f"{d}/tokens.txt",
            num_threads=4,
            model_type="nemo_transducer",
        )
        self.voice = PiperVoice.load(os.environ["CALL_VOICE"])
        self.rate_out = self.voice.config.sample_rate

    def vad(self):
        c = self.sherpa.VadModelConfig()
        c.silero_vad.model = os.environ["CALL_VAD"]
        c.silero_vad.threshold = 0.5
        c.silero_vad.min_silence_duration = SILENCE
        c.silero_vad.min_speech_duration = 0.25
        c.silero_vad.max_speech_duration = 60
        c.sample_rate = RATE_IN
        return self.sherpa.VoiceActivityDetector(c, buffer_size_in_seconds=90)

    def hear(self, samples):
        s = self.asr.create_stream()
        s.accept_waveform(RATE_IN, samples)
        self.asr.decode_stream(s)
        return s.result.text.strip()

    def say(self, text):
        return b"".join(c.audio_int16_bytes for c in self.voice.synthesize(text))


# ---- A call -------------------------------------------------------------


class Call:
    def __init__(self, ws, models, brain=None):
        self.ws, self.models = ws, models
        self.brain = brain or Brain()
        self.vad = models.vad()
        self.pcm = b""
        self.talking = False
        self.reply = None  # the running answer
        self.heard = ""  # said by Kas, not answered aloud yet
        self.cut = False
        self.until = 0.0  # when the page has played all we sent
        self.root = None  # this call's thread
        self.ours = set()  # our own posts there
        self.told = set()  # and the agent's, already told
        self.tasks = set()
        self.news = asyncio.Queue()
        self.log_lock = asyncio.Lock()
        self.segments = asyncio.Queue()

    def spawn(self, coro):
        t = asyncio.create_task(coro)
        self.tasks.add(t)
        t.add_done_callback(self.tasks.discard)
        t.add_done_callback(lambda t: t.cancelled() or t.exception() and log.error("task failed", exc_info=t.exception()))
        return t

    async def tell(self, **msg):
        if not self.ws.closed:
            await self.ws.send_json(msg)

    async def run(self):
        self.spawn(self._listen())
        self.spawn(self._newsreader())
        await self.brain.start()
        await self.tell(type="ready", rate=self.models.rate_out)
        async for m in self.ws:
            if m.type.name == "BINARY":
                await self._audio(m.data)

    async def close(self):
        """Stops the talking. Work that was handed over goes on in the chat."""
        for t in list(self.tasks):
            t.cancel()
        await asyncio.gather(*self.tasks, return_exceptions=True)
        await self.brain.stop()

    async def _audio(self, data):
        import numpy as np

        self.pcm += data
        size = WINDOW * 2
        while len(self.pcm) >= size:
            w, self.pcm = self.pcm[:size], self.pcm[size:]
            self.vad.accept_waveform(np.frombuffer(w, dtype=np.int16).astype(np.float32) / 32768)
            talking = self.vad.is_speech_detected()
            if talking and not self.talking:
                await self._interrupted()
            self.talking = talking
            while not self.vad.empty():
                self.segments.put_nowait((time.monotonic(), np.array(self.vad.front.samples)))
                self.vad.pop()

    async def _interrupted(self):
        """Kas starts talking: stop the answer that is made or played."""
        await self.tell(type="state", state="listening")
        playing = time.monotonic() < self.until
        if self.reply and not self.reply.done():
            self.reply.cancel()
        if playing:
            self.cut = True
            self.until = 0
            await self.tell(type="stop")

    async def _listen(self):
        while True:
            ended, samples = await self.segments.get()
            await self.tell(type="state", state="thinking")
            text = await asyncio.to_thread(self.models.hear, samples)
            log.info("heard %.1fs in %.2fs", len(samples) / RATE_IN, time.monotonic() - ended)
            if text:
                await self.tell(type="text", who="Kas", text=text)
                # Went on after a pause, before an answer: one message.
                self.heard = f"{self.heard} {text}".strip()
            if self.talking or not self.heard:
                await self.tell(type="state", state="listening")
                continue
            await self._answer(self.heard, ended)

    async def _answer(self, text, since=None, kas=True):
        old = self.reply
        if old and not old.done():
            old.cancel()
        if old:
            await asyncio.gather(old, return_exceptions=True)
        self.reply = self.spawn(self._speak(text, since, kas))

    async def _speak(self, text, since, kas):
        said, speech = [], Speech()
        prompt = f"[onderbroken] {text}" if self.cut else text
        self.cut = False
        try:
            stream = self.brain.ask(prompt)
            try:
                async for t in stream:
                    for s in speech.feed(t):
                        await self._sentence(s, said, since, kas)
                for s in speech.end():
                    await self._sentence(s, said, since, kas)
            finally:
                await stream.aclose()
            self.heard = "" if kas else self.heard
            for w in speech.work:
                self.spawn(self._work(w))
        except (asyncio.CancelledError, ConnectionError):
            raise
        except Exception as e:
            log.exception("no answer")
            self.heard = ""
            await self._sentence("Er ging iets mis, probeer het nog eens.", said, since, kas)
            await self.tell(type="error", text=str(e))
        finally:
            if said:
                kas_line = f"**Kas:** {text}\n\n" if kas else ""
                self.spawn(self._log(f"{kas_line}**Reinout:** {' '.join(said)}"))
        await self.tell(type="state", state="listening")

    async def _sentence(self, text, said, since, kas):
        audio = await asyncio.to_thread(self.models.say, text)
        if not said and since:
            log.info("first sound %.2fs after the end of speech", time.monotonic() - since)
        if kas:
            self.heard = ""
        said.append(text)
        now = time.monotonic()
        self.until = max(now, self.until) + len(audio) / 2 / self.models.rate_out
        await self.tell(type="text", who="Reinout", text=text)
        await self.ws.send_bytes(audio)

    # -- the chat --

    async def _thread(self):
        if not self.root:
            r = await parley("post", room=ROOM, thread="main", body=f"📞 Gesprek van {datetime.datetime.now():%H:%M}")
            self.root = re.search(r"\((\$[^)]+)\)", r)[1]
        return self.root

    async def _log(self, body):
        async with self.log_lock:
            try:
                r = await parley("post", room=ROOM, thread=await self._thread(), body=body)
                self.ours.add(re.search(r"\((\$[^)]+)\)", r)[1])
            except Exception as e:
                log.warning("not in the chat: %s", e)
                await self.tell(type="error", text=f"Niet in de chat gezet: {e}")

    async def _work(self, order):
        try:
            async with self.log_lock:
                root = await self._thread()
                since = int(time.time())
                await parley(
                    "schedule", room=ROOM, thread=root, **{"in": "1s"},
                    prompt="Uit een telefoongesprek met Kas (de belpagina; dit komt uit spraakherkenning, dus "
                    "er kan iets verkeerd verstaan zijn). Je `post`s in deze thread worden aan Kas voorgelezen "
                    "zolang het gesprek duurt: begin met het antwoord in een of twee gewone zinnen. Vraag eerst "
                    f"bevestiging in de chat voor iets dat moeilijk terug te draaien is.\n\nOpdracht: {order}",
                )  # fmt: skip
            await self.tell(type="work", text=order)
        except Exception as e:
            log.exception("work not handed over")
            self.news.put_nowait(f"Het doorgeven is mislukt, er gebeurt nu niets: {e}")
            return
        end = time.time() + WORK_TIMEOUT
        while time.time() < end:
            await asyncio.sleep(5)
            try:
                page = await parley("read", room=ROOM, thread=root, since=str(since), limit=50)
            except Exception as e:
                log.warning("cannot read the thread: %s", e)
                continue
            async with self.log_lock:  # a post of ours has its ID noted by now
                for i, sender, body in posts_in(page):
                    if i in self.ours or i in self.told or i == root or not sender.startswith("@agent:"):
                        continue
                    self.told.add(i)
                    self.news.put_nowait(body[:4000])

    async def _newsreader(self):
        """Tells results when nobody is talking."""
        while True:
            body = await self.news.get()
            while self.talking or self.heard or time.monotonic() < self.until + 0.7 or (self.reply and not self.reply.done()):
                await asyncio.sleep(0.2)
            await self._answer(f"[werk klaar] {body}", kas=False)


# ---- Web ----------------------------------------------------------------


def app(models, devices, page):
    from aiohttp import web

    current = {}

    async def index(_):
        return web.Response(
            text=page, content_type="text/html",
            headers={
                "Cache-Control": "no-store",
                "Content-Security-Policy": "default-src 'none'; script-src 'unsafe-inline' blob:; style-src 'unsafe-inline'; "
                f"connect-src {URL.replace('http', 'ws', 1)}; worker-src blob:; frame-ancestors 'none'",
            },
        )  # fmt: skip

    async def call(req):
        # A page of someone else's in the same browser may not call.
        if req.headers.get("Origin") != URL:
            raise web.HTTPForbidden()
        ws = web.WebSocketResponse(heartbeat=20, max_msg_size=1 << 20)
        await ws.prepare(req)
        try:
            hello = await ws.receive_json(timeout=AUTH_TIMEOUT)
            if code := hello.get("enroll"):
                if token := devices.enroll(str(code)):
                    await ws.send_json({"type": "enrolled", "token": token})
                else:
                    await ws.send_json({"type": "denied", "text": "Deze link is al gebruikt of verlopen."})
                return ws
            if not devices.knows(str(hello.get("token", ""))):
                await ws.send_json({"type": "denied", "text": "Dit apparaat is niet gekoppeld."})
                return ws
        except (TypeError, ValueError, AttributeError, asyncio.TimeoutError):
            return ws  # aiohttp closes it
        if old := current.get("ws"):
            await old.close()
        current["ws"] = ws
        c = Call(ws, models)
        log.info("call started")
        try:
            await c.run()
        finally:
            await c.close()
            if current.get("ws") is ws:
                del current["ws"]
            log.info("call ended")
        return ws

    a = web.Application()
    a.add_routes([web.get("/", index), web.get("/call", call)])
    return a


def main():
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    devices = Devices(STATE / "devices.json")
    if sys.argv[1:] == ["enroll"]:
        print(f"{URL}/#e={devices.code()}")
    elif sys.argv[1:] == ["serve"]:
        from aiohttp import web

        page, path = Path(os.environ["CALL_PAGE"]).read_text(), Path(os.environ["CALL_SOCKET"])
        models = Models()
        path.unlink(missing_ok=True)
        sock = socket.socket(socket.AF_UNIX)
        # Only we and CALL_GROUP (Caddy) may connect.
        old = os.umask(0o177)
        sock.bind(str(path))
        os.umask(old)
        if group := os.environ.get("CALL_GROUP"):
            shutil.chown(path, group=group)
            path.chmod(0o660)
        web.run_app(app(models, devices, page), sock=sock, access_log=None)
    else:
        sys.exit(__doc__)


if __name__ == "__main__":
    main()
