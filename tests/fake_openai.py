"""A local stand-in for the OpenAI Chat Completions endpoint that speaks the real wire format."""

import json
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any

from openai import AsyncOpenAI

USAGE: dict[str, Any] = {
    "prompt_tokens": 25,
    "completion_tokens": 9,
    "total_tokens": 34,
    "prompt_tokens_details": {"cached_tokens": 0},
}


class FakeOpenAIServer:
    """POST /v1/chat/completions on 127.0.0.1. Records every JSON body in `requests` and replies
    "Echo: <last user message>" unless `content` is set. Tweak the attributes per test."""

    def __init__(self) -> None:
        self.requests: list[dict[str, Any]] = []
        self.delay = 0.0  # seconds before replying
        self.status = 200  # anything else returns an OpenAI error body with message "model down"
        self.content: str | None = None  # None = echo
        self.usage: dict[str, Any] | None = dict(USAGE)  # None = no "usage" key
        self.extra: dict[str, Any] = {}  # extra top-level keys, e.g. {"cost_usd": 0.0001}
        fake = self

        class Handler(BaseHTTPRequestHandler):
            def do_POST(self) -> None:
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                fake.requests.append(body)
                time.sleep(fake.delay)
                self._send(fake.status, fake._reply(body))

            def _send(self, status: int, payload: dict[str, Any]) -> None:
                data = json.dumps(payload).encode()
                try:
                    self.send_response(status)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(data)))
                    self.end_headers()
                    self.wfile.write(data)
                except (BrokenPipeError, ConnectionResetError):
                    pass  # the client gave up first (e.g. a timeout test)

            def log_message(self, format: str, *args: Any) -> None:
                pass  # keep the test output clean

        self._httpd = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self._httpd.daemon_threads = True
        threading.Thread(target=self._httpd.serve_forever, kwargs={"poll_interval": 0.01}, daemon=True).start()

    @property
    def base_url(self) -> str:
        return f"http://127.0.0.1:{self._httpd.server_port}/v1"

    def client(self) -> AsyncOpenAI:
        return AsyncOpenAI(api_key="test-key", base_url=self.base_url, max_retries=0)

    def close(self) -> None:
        self._httpd.shutdown()
        self._httpd.server_close()

    def _reply(self, body: dict[str, Any]) -> dict[str, Any]:
        if self.status != 200:
            return {"error": {"message": "model down", "type": "server_error"}}
        content = self.content
        if content is None:
            content = f"Echo: {[m for m in body['messages'] if m['role'] == 'user'][-1]['content']}"
        reply: dict[str, Any] = {
            "id": f"chatcmpl-{len(self.requests)}",
            "object": "chat.completion",
            "created": 0,
            "model": body["model"],
            "choices": [
                {"index": 0, "message": {"role": "assistant", "content": content}, "finish_reason": "stop"}
            ],
            **self.extra,
        }
        if self.usage is not None:
            reply["usage"] = self.usage
        return reply
