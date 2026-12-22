"""Run by the flake's build of `call`, with the real speech models and a fake `claude`."""

import asyncio
import importlib.util
import json
import os
import stat
import tempfile
import unittest
from pathlib import Path

import numpy as np

TMP = Path(tempfile.mkdtemp())
os.environ["CALL_STATE"] = str(TMP / "state")
os.environ["PARLEY_DATA_DIR"] = str(TMP / "parley")
os.environ["PARLEY_CLAUDE"] = str(TMP / "claude")
os.environ["CALL_URL"] = "http://call.test"
spec = importlib.util.spec_from_file_location("call", Path(__file__).with_name("parley-call.py"))
call = importlib.util.module_from_spec(spec)
spec.loader.exec_module(call)

FAKE = r"""#!/usr/bin/env python3
import json, sys, time
for line in sys.stdin:
    m = json.loads(line)
    if m["type"] == "user":
        q = m["message"]["content"]
        words = ("Goed gehoord, dank je. <we", "rk>zoek dit op</werk>") if "werk" not in q else ("Klaar is het.",)
        for t in words:
            print(json.dumps({"type": "stream_event", "event": {"delta": {"text": t}}}), flush=True)
        if "lang" in q:
            continue  # answers until it is interrupted
    print(json.dumps({"type": "result", "result": ""}), flush=True)
"""


class Text(unittest.TestCase):
    def test_sentences_and_work(self):
        s = call.Speech()
        out = []
        for t in ("Dat zoek ik uit. Mome", "nt! <we", "rk>kijk\nnaar x. En y", ".</werk>"):
            out += s.feed(t)
        self.assertEqual(out, ["Dat zoek ik uit.", "Moment!"])
        self.assertEqual(s.end(), [])
        self.assertEqual(s.work, ["kijk\nnaar x. En y."])

    def test_unfinished_work_is_dropped(self):
        s = call.Speech()
        self.assertEqual(s.feed("Ja. <werk>half"), ["Ja."])
        self.assertEqual((s.end(), s.work), ([], []))

    def test_plain_less_than_is_spoken(self):
        s = call.Speech()
        self.assertEqual(s.feed("Als a < b"), [])
        self.assertEqual(s.end(), ["Als a < b"])

    def test_posts(self):
        page = (
            "2 message(s) from !r (newest first, 9 events scanned):\n"
            "\n--- 2026-12-22 20:56 UTC, @kas:x in thread $r (-)\nnee\n"
            "\n--- 2026-12-22 20:57 UTC, @agent:x in thread $r ($b)\nEen\n\n--- twee\n"
            "\nNothing more matches.\n"
        )
        self.assertEqual(call.posts_in(page), [("$b", "@agent:x", "Een\n\n--- twee")])


class Pairing(unittest.TestCase):
    def test_a_code_works_once_and_expires(self):
        d = call.Devices(TMP / "d" / "devices.json")
        c = d.code()
        token = d.enroll(c)
        self.assertTrue(d.knows(token))
        self.assertIsNone(d.enroll(c))
        self.assertIsNone(d.enroll(d.code(now=1)))
        self.assertFalse(d.knows(c) or d.knows(""))
        self.assertNotIn(token, d.path.read_text())
        self.assertEqual(stat.S_IMODE(d.path.stat().st_mode), 0o600)


class Talking(unittest.IsolatedAsyncioTestCase):
    @classmethod
    def setUpClass(cls):
        import sys

        fake = TMP / "claude"
        fake.write_text(FAKE.replace("/usr/bin/env python3", sys.executable))
        fake.chmod(0o755)
        cls.models = call.Models()

    async def asyncSetUp(self):
        from aiohttp.test_utils import TestClient, TestServer

        self.calls = []

        async def parley(tool, **args):
            self.calls.append((tool, args))
            return "Posted ($x)." if tool == "post" else ""

        call.parley = parley
        self.devices = call.Devices(TMP / "t" / "devices.json")
        self.web = TestClient(TestServer(call.app(self.models, self.devices, "page")))
        await self.web.start_server()

    async def asyncTearDown(self):
        await self.web.close()

    def spoken(self, text):
        """Text as microphone audio, from our own voice."""
        x = np.frombuffer(self.models.say(text), dtype=np.int16)
        n = int(len(x) * 16000 / self.models.rate_out)
        y = np.interp(np.linspace(0, len(x) - 1, n), np.arange(len(x)), x).astype(np.int16)
        return y.tobytes()

    async def dial(self):
        ws = await self.web.ws_connect("/call", headers={"Origin": call.URL})
        await ws.send_json({"token": self.devices.enroll(self.devices.code())})
        self.assertEqual((await ws.receive_json(timeout=20))["type"], "ready")
        return ws

    async def send(self, ws, pcm):
        for i in range(0, len(pcm), 1280):
            await ws.send_bytes(pcm[i : i + 1280])

    async def until(self, ws, want):
        got = []
        async with asyncio.timeout(40):
            while True:
                m = await ws.receive()
                got.append(json.loads(m.data) if m.type.name == "TEXT" else {"type": "audio", "size": len(m.data)})
                if want(got[-1]):
                    return got

    async def test_only_our_page_and_known_devices(self):
        r = await self.web.get("/call", headers={"Origin": "https://evil.example"})
        self.assertEqual(r.status, 403)
        ws = await self.web.ws_connect("/call", headers={"Origin": call.URL})
        await ws.send_json({"token": "guess"})
        self.assertEqual((await ws.receive_json())["type"], "denied")

    async def test_a_turn_is_heard_answered_and_handed_over(self):
        ws = await self.dial()
        await self.send(ws, self.spoken("Kun je mij goed verstaan?") + bytes(32000 * 2))
        got = await self.until(ws, lambda m: m["type"] == "work")
        texts = [(m["who"], m["text"]) for m in got if m["type"] == "text"]
        self.assertIn("verstaan", texts[0][1])
        self.assertEqual(texts[1], ("Reinout", "Goed gehoord, dank je."))
        self.assertTrue(any(m["type"] == "audio" and m["size"] > 10000 for m in got))
        orders = [a for t, a in self.calls if t == "schedule"]
        self.assertEqual(len(orders), 1)
        self.assertIn("zoek dit op", orders[0]["prompt"])
        self.assertEqual(orders[0]["thread"], "$x")
        await ws.close()

    async def test_talking_stops_the_answer(self):
        ws = await self.dial()
        await self.send(ws, self.spoken("Vertel mij een lang verhaal.") + bytes(32000 * 2))
        await self.until(ws, lambda m: m["type"] == "audio")
        await self.send(ws, self.spoken("Stop maar, ik heb genoeg gehoord.") + bytes(32000 * 2))
        await self.until(ws, lambda m: m["type"] == "stop")
        got = await self.until(ws, lambda m: m["type"] == "audio")
        self.assertIn("genoeg", next(m["text"] for m in got if m["type"] == "text" and m["who"] == "Kas"))
        await ws.close()


if __name__ == "__main__":
    unittest.main()
