import json
import unittest
from unittest.mock import MagicMock, patch

import app

fact = "Apollo 11 landed on the Moon in 1969."
wrong = "Apollo 11 landed on the Moon in 1982."


class Tests(unittest.TestCase):
    def test_invalid(self):
        with self.assertRaises(ValueError):
            app.audit(dict(source="", draft=fact))

    def test_unrelated(self):
        self.assertEqual(
            app.audit(dict(source=fact, draft="Cats sleep."))["answer"], ""
        )

    def test_exact(self):
        self.assertEqual(app.check(fact, [fact], False)["verdict"], "Supported")
        self.assertEqual(app.check(wrong, [fact], False)["verdict"], "Unknown")

    @patch("app.urllib.request.urlopen")
    def test_generation_contract(self, call):
        response = MagicMock()
        response.read.return_value = json.dumps(
            dict(done=True, response=json.dumps(dict(claim=fact, answer="1969")))
        )
        call.return_value.__enter__.return_value = response
        self.assertEqual(
            app.audit(dict(source=fact, draft="When?", ask=True))["answer"], fact
        )

    @unittest.skipUnless(
        (app.MODEL / "model_quantized.onnx").exists(), "download model first"
    )
    def test_nli(self):
        source = "The Apollo 11 mission landed on the Moon in 1969."
        rows = app.audit(dict(source=source, draft=fact + " " + wrong))["rows"]
        self.assertEqual([r["verdict"] for r in rows], ["Supported", "Contradicted"])

    @unittest.skipUnless(
        (app.MODEL / "model_quantized.onnx").exists(), "download model first"
    )
    def test_conflict(self):
        out = app.audit(dict(source=fact + " " + wrong, draft=fact))
        self.assertEqual(out["rows"][0]["verdict"], "Conflict")
        self.assertEqual(out["answer"], "")

    def test_schema(self):
        for item in [
            None,
            [],
            dict(source=fact, draft=fact, ask="true"),
            dict(source=123, draft=fact),
        ]:
            with self.assertRaises(ValueError):
                app.audit(item)

    @patch("app.generate", return_value=(fact, "1982"))
    def test_missing_span(self, _):
        out = app.audit(dict(source=fact, draft="When?", ask=True))
        self.assertEqual((out["answer"], out["short_answer"]), ("", ""))

    @patch("app.generate", return_value=("", ""))
    def test_abstention(self, _):
        self.assertFalse(app.audit(dict(source=fact, draft="Who?", ask=True))["answer"])

    @patch("app.urllib.request.urlopen", side_effect=TimeoutError)
    def test_timeout(self, _):
        with self.assertRaises(app.UpstreamError):
            app.generate("When?", fact)

    def test_routes(self):
        import io

        import server

        for method, path, body, origin, expected in [
            ("GET", "/health", b"", "local", 200),
            ("GET", "/health", b"", "https://untrusted.example", 403),
            ("POST", "/audit", b"bad", "local", 400),
            ("POST", "/audit", b"{}", "local", 400),
            ("GET", "/missing", b"", "local", 404),
        ]:
            host = f"localhost:{server.port}"
            env = dict(
                PATH_INFO=path,
                REQUEST_METHOD=method,
                CONTENT_TYPE="application/json",
                HTTP_HOST=host,
                HTTP_ORIGIN="http://" + host if origin == "local" else origin,
            )
            env["wsgi.input"] = io.BytesIO(body)
            start = MagicMock()
            server.handle(env, start)
            self.assertEqual(int(start.call_args.args[0][:3]), expected)

    def test_corrupt_model(self):
        from integrity import verify
        import tempfile
        from pathlib import Path

        with tempfile.TemporaryDirectory() as d:
            (Path(d) / "tokenizer.json").write_text("{}")
            with self.assertRaises(RuntimeError):
                verify(Path(d))

    def test_rate_limit(self):
        import server, collections

        with (
            patch.object(server, "recent", collections.deque()),
            patch("server.time.monotonic", return_value=100) as now,
        ):
            for _ in range(60):
                self.assertTrue(server.allowed())
            self.assertFalse(server.allowed())
            now.return_value = 161
            self.assertTrue(server.allowed())

    @patch("app.urllib.request.urlopen")
    def test_truncated(self, call):
        reply = call.return_value.__enter__.return_value
        reply.read.return_value = json.dumps(
            dict(done=True, done_reason="length", response="{}")
        )
        with self.assertRaises(app.UpstreamError):
            app.generate("When?", fact)
