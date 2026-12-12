"""A local stand-in for the OpenAI Chat Completions endpoint that speaks the real wire format."""

import json
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any, Final

import httpx2
from openai import AsyncOpenAI, DefaultAsyncHttpxClient

API_KEY: Final = "test-key"
NULL: Final = object()  # content=NULL replies with "content": null
USAGE: Final[dict[str, Any]] = {
    "prompt_tokens": 25,
    "completion_tokens": 9,
    "total_tokens": 34,
    "prompt_tokens_details": {"cached_tokens": 0},
}


class FakeOpenAIServer:
    """POST /v1/chat/completions on 127.0.0.1. Records every JSON body in `requests` and every
    Authorization header in `authorizations`, and replies "Echo: <last user message>" unless
    `content` is set. Tweak the attributes per test. Clear `gate` to hold the replies until it is
    set again: that gives a deterministic "the turn is in flight" window without sleeps."""

    def __init__(self) -> None:
        self.requests: list[dict[str, Any]] = []
        self.authorizations: list[str | None] = []
        self.gate = threading.Event()
        self.gate.set()
        self.delay = 0.0  # seconds before replying
        self.status = 200  # anything else returns an OpenAI error body with message "model down"
        self.content: object = None  # None = echo, NULL = JSON null, a str = that text
        self.choices: list[dict[str, Any]] | None = None  # overrides the whole choices list
        self.finish_reason = "stop"
        self.usage: dict[str, Any] | None = dict(USAGE)  # None = no "usage" key
        self.extra: dict[str, Any] = {}  # extra top-level keys, e.g. {"cost_usd": 0.0001}
        fake = self

        class Handler(BaseHTTPRequestHandler):
            def do_POST(self) -> None:
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                fake.requests.append(body)
                fake.authorizations.append(self.headers.get("Authorization"))
                fake.gate.wait(10)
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
                except BrokenPipeError, ConnectionResetError:
                    pass  # the client gave up first (e.g. a timeout test)

            def log_message(self, format: str, *args: Any) -> None:
                pass  # keep the test output clean

        self._httpd = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self._httpd.daemon_threads = True
        threading.Thread(target=self._httpd.serve_forever, kwargs={"poll_interval": 0.01}, daemon=True).start()

    @property
    def base_url(self) -> str:
        return f"http://127.0.0.1:{self._httpd.server_port}/v1"

    def client(self, **options: Any) -> AsyncOpenAI:
        # trust_env=False: never route the test traffic through a proxy from the developer's env
        http_client = DefaultAsyncHttpxClient(trust_env=False, timeout=httpx2.Timeout(10.0))
        return AsyncOpenAI(api_key=API_KEY, base_url=self.base_url, max_retries=0, http_client=http_client, **options)

    def close(self) -> None:
        self.gate.set()
        self._httpd.shutdown()
        self._httpd.server_close()

    def _reply(self, body: dict[str, Any]) -> dict[str, Any]:
        if self.status != 200:
            return {"error": {"message": "model down", "type": "server_error"}}
        content = self.content
        if content is None:
            content = f"Echo: {[m for m in body['messages'] if m['role'] == 'user'][-1]['content']}"
        elif content is NULL:
            content = None
        choices = self.choices
        if choices is None:
            message = {"role": "assistant", "content": content}
            choices = [{"index": 0, "message": message, "finish_reason": self.finish_reason}]
        reply: dict[str, Any] = {
            "id": f"chatcmpl-{len(self.requests)}",
            "object": "chat.completion",
            "created": 0,
            "model": body["model"],
            "choices": choices,
            **self.extra,
        }
        if self.usage is not None:
            reply["usage"] = self.usage
        return reply
