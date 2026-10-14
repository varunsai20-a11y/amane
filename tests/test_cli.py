"""Tests for terminal CLI interface."""

from unittest.mock import patch
import pytest

from amane.cli import main, run_repl
from amane.providers.base import (
    LLMProvider,
    ProviderConnectionError,
    ProviderTimeoutError,
)


class FakeProvider:
    """In-memory fake provider adhering to LLMProvider protocol for CLI testing."""

    def __init__(
        self,
        responses: list[str | Exception] | None = None,
        default_response: str = "Fake response",
    ) -> None:
        self.responses = list(responses) if responses is not None else []
        self.default_response = default_response
        self.prompts: list[str] = []
        self.close_count = 0

    def generate(self, prompt: str) -> str:
        self.prompts.append(prompt)
        if self.responses:
            item = self.responses.pop(0)
            if isinstance(item, Exception):
                raise item
            return item
        return self.default_response

    def close(self) -> None:
        self.close_count += 1

    def __enter__(self) -> "FakeProvider":
        return self

    def __exit__(self, exc_type: object, exc_val: object, exc_tb: object) -> None:
        self.close()


def test_fake_provider_implements_protocol() -> None:
    """Verify FakeProvider satisfies LLMProvider protocol."""
    provider = FakeProvider()
    assert isinstance(provider, LLMProvider)
    provider.close()


def test_exit_command_slash_exit() -> None:
    """Verify /exit terminates loop cleanly, prints Goodbye! once, and closes provider once."""
    provider = FakeProvider()
    outputs: list[str] = []
    inputs = iter(["/exit"])

    exit_code = run_repl(
        provider=provider,
        input_fn=lambda _: next(inputs),
        print_fn=outputs.append,
    )

    assert exit_code == 0
    assert outputs.count("Goodbye!") == 1
    assert provider.prompts == []
    assert provider.close_count == 1


def test_exit_command_slash_quit() -> None:
    """Verify /quit terminates loop cleanly, prints Goodbye! once, and closes provider once."""
    provider = FakeProvider()
    outputs: list[str] = []
    inputs = iter(["/quit"])

    exit_code = run_repl(
        provider=provider,
        input_fn=lambda _: next(inputs),
        print_fn=outputs.append,
    )

    assert exit_code == 0
    assert outputs.count("Goodbye!") == 1
    assert provider.prompts == []
    assert provider.close_count == 1


def test_exit_command_case_insensitive() -> None:
    """Verify /EXIT and /QUIT work case-insensitively."""
    provider = FakeProvider()
    outputs: list[str] = []
    inputs = iter(["/EXIT"])

    exit_code = run_repl(
        provider=provider,
        input_fn=lambda _: next(inputs),
        print_fn=outputs.append,
    )

    assert exit_code == 0
    assert outputs.count("Goodbye!") == 1
    assert provider.close_count == 1


def test_exit_command_with_utf8_bom() -> None:
    """Verify input prefixed with UTF-8 BOM from PowerShell pipes exits cleanly."""
    provider = FakeProvider()
    outputs: list[str] = []
    inputs = iter(["\ufeff/exit"])

    exit_code = run_repl(
        provider=provider,
        input_fn=lambda _: next(inputs),
        print_fn=outputs.append,
    )

    assert exit_code == 0
    assert outputs.count("Goodbye!") == 1
    assert provider.close_count == 1


def test_exit_command_with_cp1252_bom() -> None:
    """Verify input prefixed with cp1252-decoded UTF-8 BOM exits cleanly."""
    provider = FakeProvider()
    outputs: list[str] = []
    inputs = iter(["\u00ef\u00bb\u00bf/quit"])

    exit_code = run_repl(
        provider=provider,
        input_fn=lambda _: next(inputs),
        print_fn=outputs.append,
    )

    assert exit_code == 0
    assert outputs.count("Goodbye!") == 1
    assert provider.close_count == 1


def test_prompt_preserves_leading_international_characters() -> None:
    """Verify prompts starting with characters like Spanish inverted question mark are preserved."""
    provider = FakeProvider(responses=["¡Muy bien!"])
    outputs: list[str] = []
    inputs = iter(["¿Cómo estás?", "/exit"])

    exit_code = run_repl(
        provider=provider,
        input_fn=lambda _: next(inputs),
        print_fn=outputs.append,
    )

    assert exit_code == 0
    assert provider.prompts == ["¿Cómo estás?"]
    assert any("Amane: ¡Muy bien!" in line for line in outputs)
    assert outputs.count("Goodbye!") == 1
    assert provider.close_count == 1


def test_keyboard_interrupt_terminates_cleanly() -> None:
    """Verify KeyboardInterrupt prints Goodbye! once, returns 0, and closes provider once."""
    provider = FakeProvider()
    outputs: list[str] = []

    def raise_interrupt(_: str) -> str:
        raise KeyboardInterrupt()

    exit_code = run_repl(
        provider=provider,
        input_fn=raise_interrupt,
        print_fn=outputs.append,
    )

    assert exit_code == 0
    assert outputs.count("Goodbye!") == 1
    assert provider.close_count == 1


def test_eof_error_terminates_cleanly() -> None:
    """Verify EOFError prints Goodbye! once, returns 0, and closes provider once."""
    provider = FakeProvider()
    outputs: list[str] = []

    def raise_eof(_: str) -> str:
        raise EOFError()

    exit_code = run_repl(
        provider=provider,
        input_fn=raise_eof,
        print_fn=outputs.append,
    )

    assert exit_code == 0
    assert outputs.count("Goodbye!") == 1
    assert provider.close_count == 1


def test_blank_and_whitespace_input_ignored() -> None:
    """Verify empty/whitespace lines are ignored without invoking generate."""
    provider = FakeProvider()
    outputs: list[str] = []
    inputs = iter(["", "   ", "\t  \n", "/exit"])

    exit_code = run_repl(
        provider=provider,
        input_fn=lambda _: next(inputs),
        print_fn=outputs.append,
    )

    assert exit_code == 0
    assert provider.prompts == []
    assert provider.close_count == 1


def test_successful_prompt_generation() -> None:
    """Verify valid prompt calls provider.generate and prints formatted response."""
    provider = FakeProvider(responses=["Hello there!"])
    outputs: list[str] = []
    inputs = iter(["Hi", "/exit"])

    exit_code = run_repl(
        provider=provider,
        input_fn=lambda _: next(inputs),
        print_fn=outputs.append,
    )

    assert exit_code == 0
    assert provider.prompts == ["Hi"]
    assert any("Amane: Hello there!" in line for line in outputs)
    assert outputs.count("Goodbye!") == 1
    assert provider.close_count == 1


def test_multiple_prompt_turns() -> None:
    """Verify multiple successive prompts within one session."""
    provider = FakeProvider(responses=["Response 1", "Response 2"])
    outputs: list[str] = []
    inputs = iter(["First query", "Second query", "/exit"])

    exit_code = run_repl(
        provider=provider,
        input_fn=lambda _: next(inputs),
        print_fn=outputs.append,
    )

    assert exit_code == 0
    assert provider.prompts == ["First query", "Second query"]
    assert any("Amane: Response 1" in line for line in outputs)
    assert any("Amane: Response 2" in line for line in outputs)
    assert provider.close_count == 1


def test_provider_error_handled_without_crashing() -> None:
    """Verify ProviderError is caught and displayed while loop continues."""
    provider = FakeProvider(
        responses=[
            ProviderConnectionError("Connection refused by host"),
            "Recovered answer",
        ]
    )
    outputs: list[str] = []
    inputs = iter(["trigger error", "retry query", "/exit"])

    exit_code = run_repl(
        provider=provider,
        input_fn=lambda _: next(inputs),
        print_fn=outputs.append,
    )

    assert exit_code == 0
    assert provider.prompts == ["trigger error", "retry query"]
    assert any("[Error] Connection refused by host" in line for line in outputs)
    assert any("Amane: Recovered answer" in line for line in outputs)
    assert provider.close_count == 1


def test_provider_timeout_handled_without_crashing() -> None:
    """Verify ProviderTimeoutError is caught and displayed."""
    provider = FakeProvider(responses=[ProviderTimeoutError("Request timed out after 30s")])
    outputs: list[str] = []
    inputs = iter(["slow prompt", "/exit"])

    exit_code = run_repl(
        provider=provider,
        input_fn=lambda _: next(inputs),
        print_fn=outputs.append,
    )

    assert exit_code == 0
    assert any("[Error] Request timed out after 30s" in line for line in outputs)
    assert provider.close_count == 1


def test_unexpected_exception_propagates_and_cleans_up() -> None:
    """Verify non-ProviderError exceptions propagate out and provider is closed."""
    provider = FakeProvider(responses=[ValueError("Unexpected programming bug")])
    inputs = iter(["trigger bug"])

    with pytest.raises(ValueError, match="Unexpected programming bug"):
        run_repl(
            provider=provider,
            input_fn=lambda _: next(inputs),
            print_fn=lambda _: None,
        )

    assert provider.close_count == 1


def test_default_provider_lifecycle() -> None:
    """Verify default OllamaProvider is created and closed when provider is None."""
    with patch("amane.cli.OllamaProvider") as mock_provider_cls:
        mock_instance = mock_provider_cls.return_value
        exit_code = run_repl(
            provider=None,
            input_fn=lambda _: "/exit",
            print_fn=lambda _: None,
        )
        assert exit_code == 0
        mock_instance.close.assert_called_once()


def test_main_entrypoint() -> None:
    """Verify main() invokes run_repl."""
    with patch("amane.cli.run_repl", return_value=0) as mock_repl:
        exit_code = main()
        assert exit_code == 0
        mock_repl.assert_called_once()
