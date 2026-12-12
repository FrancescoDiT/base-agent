"""Unit tests of the configuration read from the environment."""

import dataclasses
import unittest

from base_agent.settings import ConfigError, Settings, check_openai_env

KEY = {"OPENAI_API_KEY": "test-key"}


class FromEnvTests(unittest.TestCase):
    def test_defaults_apply_when_nothing_is_set(self) -> None:
        self.assertEqual(Settings.from_env(KEY), Settings())

    def test_every_field_can_be_set_with_its_variable(self) -> None:
        env = KEY | {
            "BASE_AGENT_MODEL": "other-model",
            "BASE_AGENT_MAX_COMPLETION_TOKENS": "64",
            "BASE_AGENT_CALL_TIMEOUT_S": "2.5",
            "BASE_AGENT_MAX_RETRIES": "0",
            "BASE_AGENT_TURN_TIMEOUT_S": "10",
            "BASE_AGENT_MAX_HISTORY_TURNS": "3",
            "BASE_AGENT_MAX_QUESTION_CHARS": "100",
            "BASE_AGENT_SYSTEM_PROMPT": "Be brief.",
        }
        self.assertEqual(
            Settings.from_env(env),
            Settings(
                model="other-model",
                max_completion_tokens=64,
                call_timeout_s=2.5,
                max_retries=0,
                turn_timeout_s=10.0,
                max_history_turns=3,
                max_question_chars=100,
                system_prompt="Be brief.",
            ),
        )
        self.assertEqual(
            {f.name for f in dataclasses.fields(Settings)},
            {name.removeprefix("BASE_AGENT_").lower() for name in env if name.startswith("BASE_AGENT_")},
        )  # the test covers every field

    def test_a_value_of_the_wrong_type_is_a_config_error(self) -> None:
        with self.assertRaisesRegex(ConfigError, "BASE_AGENT_MAX_RETRIES must be a valid int, got 'two'"):
            Settings.from_env(KEY | {"BASE_AGENT_MAX_RETRIES": "two"})

    def test_the_key_is_checked_but_never_stored(self) -> None:
        settings = Settings.from_env(KEY)
        self.assertNotIn("test-key", repr(settings))


class ValidationTests(unittest.TestCase):
    def test_invalid_values_are_config_errors(self) -> None:
        cases = {
            "model": {"model": "  "},
            "max_completion_tokens": {"max_completion_tokens": 0},
            "max_history_turns": {"max_history_turns": 0},
            "max_question_chars": {"max_question_chars": 0},
            "max_retries": {"max_retries": -1},
            "call_timeout_s": {"call_timeout_s": 0},
            "nan": {"call_timeout_s": float("nan")},
            "inf": {"turn_timeout_s": float("inf")},
            "turn shorter than call": {"call_timeout_s": 60, "turn_timeout_s": 60},
        }
        for label, values in cases.items():
            with self.subTest(label), self.assertRaises(ConfigError):
                Settings(**values)  # ty: ignore[invalid-argument-type]

    def test_nan_from_the_environment_is_rejected(self) -> None:
        with self.assertRaises(ConfigError):
            Settings.from_env(KEY | {"BASE_AGENT_TURN_TIMEOUT_S": "nan"})

    def test_shutdown_waits_longer_than_a_turn(self) -> None:
        settings = Settings(turn_timeout_s=90)
        self.assertGreater(settings.shutdown_timeout_s, settings.turn_timeout_s)

    def test_settings_are_immutable(self) -> None:
        with self.assertRaises(dataclasses.FrozenInstanceError):
            Settings().model = "x"  # ty: ignore[invalid-assignment]


class OpenAIEnvTests(unittest.TestCase):
    def test_a_missing_or_blank_key_is_a_config_error(self) -> None:
        for env in ({}, {"OPENAI_API_KEY": ""}, {"OPENAI_API_KEY": "  "}):
            with self.subTest(env=env), self.assertRaisesRegex(ConfigError, "OPENAI_API_KEY is not set"):
                check_openai_env(env)

    def test_accepted_base_urls(self) -> None:
        for url in (
            "https://api.openai.com/v1",
            "https://proxy.example.com:8443/v1",
            "http://localhost:8080/v1",
            "http://127.0.0.1:8080/v1",
            "http://127.1.2.3/v1",
            "http://[::1]:8080/v1",
        ):
            with self.subTest(url=url):
                check_openai_env(KEY | {"OPENAI_BASE_URL": url})

    def test_rejected_base_urls(self) -> None:
        for url in (
            "http://api.example.com/v1",  # the key would travel in clear text
            "http://10.0.0.5/v1",
            "http://localhost.example.com/v1",
            "ftp://api.example.com/v1",
            "https:///v1",
            "api.openai.com/v1",
            "",
        ):
            with self.subTest(url=url), self.assertRaisesRegex(ConfigError, "OPENAI_BASE_URL must be an https"):
                check_openai_env(KEY | {"OPENAI_BASE_URL": url})

    def test_from_env_checks_the_openai_variables_first(self) -> None:
        with self.assertRaises(ConfigError):
            Settings.from_env({"OPENAI_BASE_URL": "https://api.openai.com/v1"})


if __name__ == "__main__":
    unittest.main()
