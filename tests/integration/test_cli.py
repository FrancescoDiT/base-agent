"""End-to-end tests of the command line: the agent runs as a child process, reads its stdin and
talks to a local server in place of the OpenAI API."""

import os
import re
import select
import signal
import subprocess
import sys
import time
import unittest

from tests.fake_openai import FakeOpenAIServer
from tests.support import TIMEOUT, child_env

AGENT = ("-m", "base_agent")
FINAL_STATE = b"[MAIN] Final agent state: IDLE"


class CliTestCase(unittest.TestCase):
    def setUp(self) -> None:
        self.server = FakeOpenAIServer()
        self.addCleanup(self.server.close)
        self.env = child_env(self.server)

    def spawn(self, env: dict[str, str] | None = None, *, args: tuple[str, ...] = AGENT) -> subprocess.Popen[bytes]:
        proc = subprocess.Popen(
            [sys.executable, "-B", *args],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            env=self.env if env is None else env,
        )

        def reap() -> None:
            if proc.poll() is None:
                proc.kill()
            proc.communicate()

        self.addCleanup(reap)
        return proc

    def chat(
        self, stdin: bytes, env: dict[str, str] | None = None, *, args: tuple[str, ...] = AGENT
    ) -> tuple[int, str, str]:
        proc = self.spawn(env, args=args)
        out, err = proc.communicate(stdin, timeout=TIMEOUT)
        return proc.returncode, out.decode(), err.decode()

    def read_until(self, proc: subprocess.Popen[bytes], pattern: bytes, buf: bytes = b"") -> bytes:
        assert proc.stdout is not None
        deadline = time.monotonic() + TIMEOUT
        while not re.search(pattern, buf):
            remaining = deadline - time.monotonic()
            self.assertGreater(remaining, 0, f"{pattern!r} never shown: {buf!r}")
            if select.select([proc.stdout], [], [], remaining)[0]:
                chunk = os.read(proc.stdout.fileno(), 4096)
                self.assertTrue(chunk, f"stdout closed before {pattern!r}: {buf!r}")
                buf += chunk
        return buf


class ChatTests(CliTestCase):
    def test_piped_input_runs_the_turn_and_exits_on_eof(self) -> None:
        code, out, err = self.chat(b"typed on stdin\n")
        self.assertEqual(code, 0, err)
        answer = "Echo: typed on stdin"
        self.assertIn(answer, out)  # the typed line, not a hard-coded query, drove the turn
        self.assertLess(out.index(answer), out.index(FINAL_STATE.decode()))
        self.assertEqual(err, "")

    def test_the_conversation_is_kept_across_typed_lines(self) -> None:
        proc = self.spawn()
        assert proc.stdin is not None
        proc.stdin.write(b"mi chiamo Francesco\n")
        proc.stdin.flush()
        # like a person: the next line is typed only once the turn is over
        buf = self.read_until(proc, rb"REASONING -> IDLE")
        proc.stdin.write(b"come mi chiamo?\n")
        proc.stdin.close()
        self.read_until(proc, re.escape(FINAL_STATE), buf)
        self.assertEqual(proc.wait(TIMEOUT), 0)
        self.assertEqual(
            [m["content"] for m in self.server.requests[1]["messages"]],
            ["You are a helpful assistant.", "mi chiamo Francesco", "Echo: mi chiamo Francesco", "come mi chiamo?"],
        )

    def test_settings_come_from_the_environment(self) -> None:
        env = self.env | {"BASE_AGENT_MODEL": "custom-model", "BASE_AGENT_SYSTEM_PROMPT": "Be brief."}
        code, _, err = self.chat(b"ciao\n", env)
        self.assertEqual(code, 0, err)
        (body,) = self.server.requests
        self.assertEqual(body["model"], "custom-model")
        self.assertEqual(body["messages"][0], {"role": "system", "content": "Be brief."})

    def test_a_model_failure_is_shown_and_the_agent_exits_cleanly(self) -> None:
        self.server.status = 500
        code, out, err = self.chat(b"ciao\n")
        self.assertEqual(code, 0, err)
        self.assertIn("ModelCallError: HTTP 500", out)
        self.assertIn(FINAL_STATE.decode(), out)
        self.assertNotIn("Traceback", err)

    def test_the_console_entry_point_runs_the_agent(self) -> None:
        # what the base-agent script declared in pyproject.toml calls
        code, out, err = self.chat(b"", args=("-c", "import base_agent; base_agent.main()"))
        self.assertEqual(code, 0, err)
        self.assertIn(FINAL_STATE.decode(), out)


class ConfigurationTests(CliTestCase):
    def assert_config_error(self, env: dict[str, str], message: str) -> None:
        code, out, err = self.chat(b"ciao\n", env)
        self.assertEqual(code, 2)
        self.assertIn(f"base-agent: configuration error: {message}", err)
        self.assertNotIn("Traceback", err)
        self.assertNotIn("> ", out)  # it fails before the prompt
        self.assertEqual(self.server.requests, [])

    def test_a_missing_api_key_fails_before_the_prompt(self) -> None:
        env = {k: v for k, v in self.env.items() if k != "OPENAI_API_KEY"}
        self.assert_config_error(env, "OPENAI_API_KEY is not set")

    def test_a_plain_http_url_to_a_remote_host_is_refused(self) -> None:
        self.assert_config_error(self.env | {"OPENAI_BASE_URL": "http://api.example.com/v1"}, "OPENAI_BASE_URL")

    def test_an_invalid_setting_is_refused(self) -> None:
        self.assert_config_error(self.env | {"BASE_AGENT_MAX_RETRIES": "two"}, "BASE_AGENT_MAX_RETRIES")


class InterruptTests(CliTestCase):
    def test_ctrl_c_at_the_prompt_exits_promptly_with_130(self) -> None:
        proc = self.spawn()
        # the prompt means the reader thread is blocked in input(); "-> " is the logger's arrow
        self.read_until(proc, rb"(?<!-)> ")
        proc.send_signal(signal.SIGINT)  # stdin stays open: no line will ever arrive
        # TimeoutExpired here = the shutdown is waiting for the reader thread
        _, err = proc.communicate(timeout=TIMEOUT)
        self.assertEqual(proc.returncode, 130)
        self.assertNotIn(b"Traceback", err)


if __name__ == "__main__":
    unittest.main()
