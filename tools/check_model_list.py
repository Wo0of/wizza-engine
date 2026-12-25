"""Exercise model discovery and alias compatibility over HTTP without a GPU."""
import io
import json
import sys
import threading
import unittest
from contextlib import redirect_stdout
from http.client import HTTPConnection
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "server"))
import wizza_server as server


def reply(messages, **kwargs):
    yield "content", "ok"
    yield "done", {"finish_reason": "stop"}


class ModelListTests(unittest.TestCase):
    def setUp(self):
        self.rt = SimpleNamespace(
            model="wizza/local-qwen", api_key="test-key",
            aliases=["local-qwen", "Qwen", "gpt-4o", "claude-3-7-sonnet-latest"],
            engine=SimpleNamespace(max_context=8192), generate_chat_stream=reply,
        )
        httpd = server._WizzaHTTPServer(("127.0.0.1", 0), server.WizzaHTTPHandler, self.rt)
        self.addCleanup(httpd.server_close)
        threading.Thread(target=httpd.serve_forever, args=(0.05,), daemon=True).start()
        self.addCleanup(httpd.shutdown)
        self.address = httpd.server_address

    def request(self, path, body=None, auth=True):
        conn = HTTPConnection(*self.address, timeout=5)
        try:
            headers = {"Content-Type": "application/json"}
            if auth:
                headers["Authorization"] = "Bearer test-key"
            data = json.dumps(body) if body is not None else None
            conn.request("POST" if data else "GET", path, data, headers)
            response = conn.getresponse()
            return response.status, json.loads(response.read())
        finally:
            conn.close()

    def test_console_shows_canonical_model(self):
        rt = self.rt
        rt.family, rt.engine_kind = "qwen4", "native"
        rt.log_parser = SimpleNamespace(poll=lambda **kw: {})
        rt.nvml = SimpleNamespace(ok=lambda: False)
        rt.win_sys = SimpleNamespace(read=lambda: {})
        rt.gpu_name, rt.gpu_arch, rt.log_path = "RTX", "Ada", "engine.log"
        for color in (False, True):
            with redirect_stdout(io.StringIO()) as output:
                server._print_online(rt, {"drafter_label": "DFlash2 Q4"}, None, "127.0.0.1", 8090, color)
            banner = output.getvalue().splitlines()
            self.assertEqual([line for line in banner if "[wizza] MODEL" in line],
                             [f"[wizza] MODEL   {rt.model}"])
        with redirect_stdout(io.StringIO()) as output:
            status, _ = self.request("/v1/chat/completions", {
                "model": "gpt-4o", "messages": [{"role": "user", "content": "hello"}],
            })
        self.assertEqual(status, 200)
        self.assertIn("model=" + rt.model, output.getvalue())
        self.assertNotIn("gpt-4o", output.getvalue())

    def test_only_canonical_id(self):
        self.assertEqual(self.request("/v1/models", auth=False)[0], 401)
        for aliases in (self.rt.aliases, [self.rt.model, "dup", "dup"], []):
            self.rt.aliases = aliases
            status, result = self.request("/v1/models")
            self.assertEqual(status, 200)
            self.assertEqual(result["object"], "list")
            self.assertEqual([item["id"] for item in result["data"]], [self.rt.model])
            self.assertEqual(result["data"][0]["object"], "model")

    def test_aliases_still_work_after_discovery(self):
        aliases = list(self.rt.aliases)
        self.request("/v1/models")
        self.assertEqual(self.rt.aliases, aliases)
        for name in [self.rt.model, *aliases]:
            body = {"model": name, "messages": [{"role": "user", "content": "hello"}], "max_tokens": 8}
            status, result = self.request("/v1/chat/completions", body)
            self.assertEqual(status, 200, result)
            self.assertEqual(result["model"], name)
            self.assertEqual(result["choices"][0]["message"]["content"], "ok")
        body["model"] = "claude-3-7-sonnet-latest"
        status, result = self.request("/v1/messages", body)
        self.assertEqual(status, 200, result)
        self.assertEqual(result["content"][0]["text"], "ok")


if __name__ == "__main__":
    unittest.main()
