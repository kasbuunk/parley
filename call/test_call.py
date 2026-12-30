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
for room, name in (("parley", "Reinout"), ("nixos", "Wouter"), ("vz", "Paul")):
    d = TMP / "parley/rooms" / f"!{room}"
    d.mkdir(parents=True)
    (d / "room.toml").write_text(f'name = "{room}"\n')
    (d / "SYSTEM.md").write_text(f"Your name is {name}. Answer to it.")
    (d / "transcript.jsonl").write_text(json.dumps({"sender": "kas", "body": f"over {room}"}) + "\n")
d = TMP / "parley/rooms/!koekoek"
d.mkdir()
(d / "room.toml").write_text('name = "koekoek"\nmembers = ["@kas:x", "@camille:x", "@lab-alert:x"]\n')
(d / "SYSTEM.md").write_text("You are **Melchior**, the house agent.")
d = TMP / "parley/rooms/!oscar"
d.mkdir()
(d / "room.toml").write_text('name = "oscar"\nmembers = ["@camille:x"]\n')
(d / "SYSTEM.md").write_text("Your name is Oscar. Camille's husband Kas is not in the room.")
(TMP / "parley/clients").mkdir()
(TMP / "parley/clients/call.toml").write_text(
    'home = "parley"\ntoken = "ab"\n[[access]]\nroom = "nixos"\nread = true\nwrite = true\n[[access]]\nroom = "vz"\nread = true\n[[access]]\nroom = "koekoek"\nread = true\nwrite = true\n[[access]]\nroom = "oscar"\nread = true\nwrite = true\n'
)
spec = importlib.util.spec_from_file_location("call", Path(__file__).with_name("parley-call.py"))
call = importlib.util.module_from_spec(spec)
spec.loader.exec_module(call)

FAKE = r"""#!/usr/bin/env python3
import json, sys, time
# The prompt is in a file: every account on the machine can read arguments.
system = open(sys.argv[sys.argv.index("--system-prompt-file") + 1]).read()
assert system and system not in sys.argv
for line in sys.stdin:
    m = json.loads(line)
    if m["type"] == "user":
        q = m["message"]["content"]
        if "sneller" in q:
            print(json.dumps({"type": "stream_event", "event": {"delta": {"text": '<stel>{"tempo": 1.5}</stel>Ik praat nu sneller.'}}}), flush=True)
            print(json.dumps({"type": "result", "result": ""}), flush=True)
            continue
        if "elkaar" in q:
            print(json.dumps({"type": "stream_event", "event": {"delta": {"text": "<stil/>"}}}), flush=True)
            print(json.dumps({"type": "result", "result": ""}), flush=True)
            continue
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


    def test_our_own_voice_is_recognised(self):
        said = "Ik ben er nog. Ik kan vanaf hier niet zien of het gesprek nog verbonden is."
        self.assertTrue(call.echoes("Ik ben er nog.", said))
        self.assertTrue(call.echoes("niet zien of het gesprek noch verbonden", said))
        self.assertFalse(call.echoes("Ja.", said))
        self.assertFalse(call.echoes("Wacht even, ik bedoel iets anders.", said))

    def test_the_name_is_recognised(self):
        for heard in ("Reinhard", "Reinhoud", "Reinoud", "Rijnhoud", "Rijnau", "Rijn hood", "Rijnood", "Rinoud", "Rijnnoud"):
            self.assertEqual(call.names(f"Hallo {heard}, hoi."), "Hallo Reinout, hoi.", heard)
        same = "De Rijn is een rivier, en hij is rijk. Reinout ook."
        self.assertEqual(call.names(same), same)
        self.assertEqual(call.names("Dat kan Parlay toch?"), "Dat kan parley toch?")


    def test_silence_is_not_spoken(self):
        for text in ("<stil/>", "<stil", "[silent]"):
            s = call.Speech()
            self.assertEqual(s.feed(text) + s.end(), [], text)


class Who(unittest.TestCase):
    def test_each_agent_has_its_own_prompt(self):
        s = call.Settings(TMP / "w" / "settings.json")
        ours, theirs = (call.agents()[r].system(s) for r in ("parley", "nixos"))
        self.assertIn("Je bent Wouter", theirs)
        self.assertIn("over nixos", theirs)
        self.assertNotIn("over parley", theirs)
        self.assertIn("staan in PROMPT", ours)
        self.assertNotIn("staan in PROMPT", theirs)
        self.assertNotRegex(ours + theirs, "@[A-Z]+@")


class Tuning(unittest.TestCase):
    def test_settings_stay_within_limits_and_are_kept(self):
        path = TMP / "s" / "settings.json"
        s = call.Settings(path)
        got = s.change({"tempo": 9, "pauze": "x", "lengte": 2.0, "drempel": float("nan"), "rm": 1, "stijl": "zeg\n je"})
        self.assertEqual(got, {"tempo": 1.8, "lengte": 2, "stijl": "zeg je"})
        self.assertEqual(call.Settings(path).now, s.now)
        self.assertEqual(s.change(["tempo"]), {})
        s.change({"standaard": True})
        self.assertEqual(call.Settings(path).now, call.Settings.defaults())

    def test_words_can_be_given_a_sound(self):
        path = TMP / "u" / "settings.json"
        s = call.Settings(path)
        s.change({"uitspraak": {"parley": "parlee", "x" * 99: "y"}})
        s.change({"uitspraak": {"nix": "niks"}})
        s = call.Settings(path)
        self.assertEqual(s["uitspraak"], {"parley": "parlee", "nix": "niks"})
        self.assertEqual(s.sounds("Je MacBook, parley en Nixos."), "Je mekboek, parlee en Nixos.")

    def test_orders_to_tune_are_not_spoken(self):
        s = call.Speech()
        self.assertEqual(s.feed('<stel>{"tempo": 1.2}</stel>Ik praat sneller. '), ["Ik praat sneller."])
        self.assertEqual(s.set, ['{"tempo": 1.2}'])


class Pairing(unittest.TestCase):
    def test_a_code_works_once_and_expires(self):
        d = call.Devices(TMP / "d" / "devices.json")
        c = d.code()
        token = d.enroll(c)
        self.assertEqual(d.who(token), "Kas")
        self.assertEqual(d.who(d.enroll(d.code("Camille"))), "Camille")
        self.assertIsNone(d.enroll(c))
        self.assertIsNone(d.enroll(d.code(now=1)))
        self.assertFalse(d.who(c) or d.who(""))
        old = {"codes": {}, "devices": {call.digest("t"): "2026-12-22"}}
        (TMP / "d" / "old.json").write_text(json.dumps(old))
        self.assertEqual(call.Devices(TMP / "d" / "old.json").who("t"), "Kas")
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
        (call.STATE / "settings.json").unlink(missing_ok=True)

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

    async def dial(self, who="Kas", **more):
        ws = await self.web.ws_connect("/call", headers={"Origin": call.URL})
        await ws.send_json({"token": self.devices.enroll(self.devices.code(who)), **more})
        self.assertEqual((await ws.receive_json(timeout=20))["type"], "ready")
        return ws

    async def send(self, ws, pcm):
        for i in range(0, len(pcm), 1280):
            await ws.send_bytes(pcm[i : i + 1280])

    async def until(self, ws, want):
        got = []
        async with asyncio.timeout(15):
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

    async def test_another_agent_is_called_in_its_own_room(self):
        ws = await self.dial(agent="nixos")
        await self.send(ws, self.spoken("Kun je mij goed verstaan?") + bytes(32000 * 2))
        got = await self.until(ws, lambda m: m["type"] == "work")
        self.assertIn("Wouter", [m.get("who") for m in got])
        self.assertEqual({a["room"] for _, a in self.calls}, {"nixos"})
        await ws.close()

    async def test_only_agents_it_may_reach_can_be_called(self):
        token = self.devices.enroll(self.devices.code())
        for hello, want in (
            ({"list": True}, {"type": "agents", "agents": [{"room": "parley", "name": "Reinout", "people": []}, {"room": "nixos", "name": "Wouter", "people": []}, {"room": "koekoek", "name": "Melchior", "people": []}]}),
            ({"agent": "vz"}, {"type": "denied", "text": "Deze agent kun je niet bellen."}),
        ):
            ws = await self.web.ws_connect("/call", headers={"Origin": call.URL})
            await ws.send_json({"token": token, **hello})
            self.assertEqual(await ws.receive_json(), want)
        ws = await self.web.ws_connect("/call", headers={"Origin": call.URL})
        await ws.send_json({"token": "guess", "list": True})
        self.assertEqual((await ws.receive_json())["type"], "denied")

    async def test_a_group_call(self):
        kas = await self.dial(agent="koekoek")
        camille = await self.dial("Camille", agent="koekoek")
        await self.until(kas, lambda m: m.get("text") == "Camille is aan de lijn")
        self.assertIn("/#koekoek", next(a["body"] for t, a in self.calls if a.get("thread") == "main"))
        # To each other: both read it, Kas hears it, and the agent is silent.
        await self.send(camille, self.spoken("Zullen we het samen met elkaar bespreken?") + bytes(32000 * 2))
        got = await self.until(kas, lambda m: m["type"] == "text")
        self.assertEqual(got[-1]["who"], "Camille")
        self.assertTrue(any(m["type"] == "audio" and m["size"] == 1282 for m in got))
        # To the agent: both hear the answer. The same words in the other phone count once.
        said = self.spoken("Kun je mij goed verstaan?") + bytes(32000 * 2)
        await self.send(kas, said)
        await self.send(camille, said)
        for ws in (kas, camille):
            got = await self.until(ws, lambda m: m["type"] == "work")
            texts = [(m["who"], m["text"]) for m in got if m["type"] == "text"]
            self.assertIn("Melchior", [who for who, _ in texts])
            self.assertEqual(len([t for _, t in texts if "verstaan" in t]), 1)
            self.assertTrue(any(m["type"] == "audio" and m["size"] > 10000 for m in got))
        await camille.close()
        await self.until(kas, lambda m: m.get("text") == "Camille heeft opgehangen")
        await kas.close()

    async def test_others_call_only_rooms_they_are_in(self):
        ws = await self.web.ws_connect("/call", headers={"Origin": call.URL})
        await ws.send_json({"token": self.devices.enroll(self.devices.code("Camille")), "list": True})
        self.assertEqual([a["room"] for a in (await ws.receive_json())["agents"]], ["koekoek", "oscar"])
        ws = await self.web.ws_connect("/call", headers={"Origin": call.URL})
        await ws.send_json({"token": self.devices.enroll(self.devices.code("Camille")), "agent": "nixos"})
        self.assertEqual((await ws.receive_json())["type"], "denied")

    async def test_a_private_room_is_only_for_who_is_in_it(self):
        ws = await self.web.ws_connect("/call", headers={"Origin": call.URL})
        await ws.send_json({"token": self.devices.enroll(self.devices.code()), "agent": "oscar"})
        self.assertEqual((await ws.receive_json())["type"], "denied")
        before = set((call.STATE / "calls").glob("*"))
        ws = await self.dial("Camille", agent="oscar")
        await self.send(ws, self.spoken("Kun je mij goed verstaan?") + bytes(32000 * 2))
        got = await self.until(ws, lambda m: m["type"] == "work")
        self.assertIn("Oscar", [m.get("who") for m in got])
        await ws.close()
        for _ in range(50):
            if any("Opgehangen" in a.get("body", "") for _, a in self.calls):
                break
            await asyncio.sleep(0.1)
        self.assertEqual({a["room"] for _, a in self.calls}, {"oscar"})
        self.assertTrue(any("**Camille:**" in a.get("body", "") for _, a in self.calls))
        # The timings are kept, the words are not.
        new = "".join(f.read_text() for f in set((call.STATE / "calls").glob("*")) - before)
        self.assertIn('"heard"', new)
        self.assertNotIn("verstaan", new)
        prompt = call.agents()["oscar"].system(call.Settings(call.STATE / "none.json"))
        self.assertIn("de agent van Camille", prompt)
        self.assertIn("husband Kas", prompt)
        self.assertNotIn("Kas", prompt.split("Achtergrond")[0])

    async def test_talking_stops_the_answer(self):
        ws = await self.dial()
        await self.send(ws, self.spoken("Vertel mij een lang verhaal.") + bytes(32000 * 2))
        await self.until(ws, lambda m: m["type"] == "audio")
        await self.send(ws, self.spoken("Stop maar, ik heb genoeg gehoord.") + bytes(32000 * 2))
        await self.until(ws, lambda m: m["type"] == "stop")
        got = await self.until(ws, lambda m: m["type"] == "audio")
        self.assertIn("genoeg", next(m["text"] for m in got if m["type"] == "text" and m["who"] == "Kas"))
        await ws.close()

    async def test_a_result_is_told_after_kas_spoke_first(self):
        c = call.Call(self.models, call.agents()["parley"])
        started = asyncio.Event()

        async def ask(text):
            started.set()
            await asyncio.sleep(60)
            yield ""

        c.brain.ask = ask
        await c._answer(call.DONE + "88 gigabyte vrij", kas=False)
        await started.wait()
        await c._interrupted()
        await asyncio.gather(c.reply, return_exceptions=True)
        self.assertEqual(c.news.get_nowait(), "88 gigabyte vrij")

    async def test_a_long_turn_is_written_out_in_pieces(self):
        ws = await self.dial()
        first = self.spoken("Gisteren ben ik met de trein naar Utrecht gegaan en daar heb ik een hele tijd in de bibliotheek gezeten, omdat het buiten zo hard regende dat ik nergens anders heen kon.")
        # A pause, but not long enough to be done.
        await self.send(ws, first + bytes(2 * int(16000 * 0.4)) + self.spoken("Daarna ging ik weer naar huis.") + bytes(32000 * 2))
        got = await self.until(ws, lambda m: m["type"] == "audio")
        texts = [m["text"] for m in got if m["type"] == "text" and m["who"] == "Kas"]
        self.assertEqual(len(texts), 1)
        self.assertRegex(texts[0], "(?s)Utrecht.*bibliotheek.*huis")
        self.assertEqual(texts[0].lower().count("daarna"), 1)
        rows = [json.loads(x) for x in max((call.STATE / "calls").glob("*")).read_text().splitlines()]
        self.assertEqual(next(r for r in rows if r["what"] == "heard")["pieces"], 2)
        await ws.close()

    async def test_the_answer_stops_while_kas_still_talks(self):
        ws = await self.dial()
        await self.send(ws, self.spoken("Vertel mij een lang verhaal.") + bytes(32000 * 2))
        await self.until(ws, lambda m: m["type"] == "audio")
        # No silence after it: he has not stopped talking.
        await self.send(ws, self.spoken("Stop maar, ik heb genoeg gehoord en wil nu iets anders vragen.")[:64000])
        async with asyncio.timeout(10):
            await self.until(ws, lambda m: m["type"] == "stop")
        await ws.close()

    async def test_it_is_told_what_it_really_changed(self):
        c = call.Call(self.models, call.agents()["parley"])

        async def shown():
            pass

        c._show_settings = shown
        await c._obey('{"pauze": 1.2}')
        self.assertIn('{"pauze": 1.2}', c.note)
        await c._obey('{"pauze": 1.2}')
        self.assertIn("niets", c.note)

    async def test_it_does_not_answer_itself(self):
        ws = await self.dial()
        await self.send(ws, self.spoken("Kun je mij goed verstaan?") + bytes(32000 * 2))
        await self.until(ws, lambda m: m["type"] == "audio")
        await self.send(ws, self.spoken("Goed gehoord, dank je.") + bytes(32000 * 2))
        got = await self.until(ws, lambda m: m["type"] == "note")
        self.assertIn("mezelf", got[-1]["text"])
        self.assertFalse(any(m["type"] == "text" and m["who"] == "Kas" for m in got))
        await ws.close()

    async def test_tuning_by_voice_works_at_once(self):
        ws = await self.dial()
        await self.send(ws, self.spoken("Kun je wat sneller praten?") + bytes(32000 * 2))
        got = await self.until(ws, lambda m: m["type"] == "audio")
        self.assertIn(1.5, [m["now"]["tempo"] for m in got if m["type"] == "settings"])
        self.assertLess(got[-1]["size"], 0.9 * len(self.models.say("Ik praat nu sneller.")))
        self.assertTrue(any(m["type"] == "timing" for m in got))
        await ws.close()

    async def test_tuning_on_the_page(self):
        ws = await self.dial()
        await ws.send_str("nonsense")
        await ws.send_json({"type": "set", "values": {"onderbreken": 1.6, "pauze": 0.4}})
        got = await self.until(ws, lambda m: m["type"] == "settings" and m["now"]["pauze"] == 0.4)
        self.assertEqual(got[-1]["now"]["onderbreken"], 1.6)
        # Now an answer is not stopped by talking, only by the button.
        await self.send(ws, self.spoken("Vertel mij een lang verhaal.") + bytes(32000))
        await self.until(ws, lambda m: m["type"] == "audio")
        await self.send(ws, self.spoken("Hallo daar.")[:32000])
        await ws.send_json({"type": "mark"})
        got = await self.until(ws, lambda m: m["type"] == "note")
        self.assertFalse(any(m["type"] == "stop" for m in got))
        await ws.send_json({"type": "hush"})
        await self.until(ws, lambda m: m["type"] == "stop")
        await ws.close()


if __name__ == "__main__":
    unittest.main()
