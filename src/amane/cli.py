"""Terminal interface for Amane."""

from collections.abc import Callable
import sys

from amane.config import Settings
from amane.providers.base import LLMProvider, ProviderError
from amane.providers.ollama import OllamaProvider

EXIT_COMMANDS = frozenset({"/exit", "/quit"})


def run_repl(
    provider: LLMProvider | None = None,
    input_fn: Callable[[str], str] = input,
    print_fn: Callable[[str], None] = print,
) -> int:
    """Run the interactive terminal REPL loop.

    Args:
        provider: An optional LLMProvider instance. If None, OllamaProvider is instantiated
            with default Settings.
        input_fn: Callable to obtain user input strings (defaults to built-in input).
        print_fn: Callable to print output strings (defaults to built-in print).

    Returns:
        Exit code (0 for clean termination).
    """
    if provider is None:
        settings = Settings()
        provider = OllamaProvider(
            base_url=settings.ollama_base_url,
            model=settings.model_name,
            timeout=settings.request_timeout_seconds,
        )

    print_fn("Amane - Local AI Assistant")
    print_fn("Type /exit or /quit to exit.")
    print_fn("")

    try:
        while True:
            try:
                user_input = input_fn("You: ")
            except (KeyboardInterrupt, EOFError):
                print_fn("Goodbye!")
                return 0

            prompt = user_input.strip()
            prompt = prompt.removeprefix("\ufeff")
            prompt = prompt.removeprefix("\u00ef\u00bb\u00bf").strip()
            if not prompt:
                continue

            if prompt.lower() in EXIT_COMMANDS:
                print_fn("Goodbye!")
                return 0

            try:
                response = provider.generate(prompt)
                print_fn(f"\nAmane: {response}\n")
            except ProviderError as exc:
                print_fn(f"\n[Error] {exc}\n")
    finally:
        provider.close()

    return 0


def main() -> int:
    """CLI entry point for Amane."""
    return run_repl()


if __name__ == "__main__":
    sys.exit(main())
