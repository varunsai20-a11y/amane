"""Explicit desktop tools. Results are displayed locally and never saved as chat."""

import asyncio
import os

from amane.agent.file_access import AgentFileAccess


HELP = """Desktop tools
/jobs discover <greenhouse|lever|ashby> <company> [limit] — Retrieve public job postings.
/research <question> — Research with your configured search provider.
/diagnostics — Read local hardware measurements.
/system — Show time, power, hardware, disk and network status.
/weather <city> — Retrieve current weather for a city.
/providers — Show configured optional providers and experimental modes.
/run-public [--javascript|--chromium] <HTTPS URL> — Read an allowlisted source in the background.
/tasks [cancel <id>] — List or cancel background reading tasks.
/inspect-source <absolute path> — Show Python definitions and imports.
/read-document <absolute path> — Read a selected document locally.
/read-public [--javascript|--chromium] <HTTPS URL> — Read a configured public site.
/remember <profile|project> <text> — Save a local memory.
/memories [profile|project] — List local memories.
Use the Tools menu to select a file without granting directory access.
Use Voice & Subtitle Settings in the tray for push-to-talk language and devices."""

COMMANDS = frozenset({"/tools", "/diagnostics", "/inspect-source", "/read-document",
                      "/read-public", "/read-screen", "/remember", "/memories", "/system", "/weather", "/providers"})


def run_local_tool(command: str, argument: str, registry, *, selected_file: str | None = None) -> str:
    if command == "/tools":
        return HELP
    if command == "/system":
        from amane.agent.status_reports import system_report

        return system_report(registry) or "The system tools are unavailable."
    if command == "/weather":
        from amane.agent.status_reports import weather_report

        if not argument:
            return "Usage: /weather <city>"
        return weather_report(registry, argument) or "The weather tool is unavailable."
    if command == "/diagnostics":
        from amane.agent.formatters import format_tool_result

        tool = registry.get("get_system_info")
        return (format_tool_result("get_system_info", tool.execute({"diagnostics": True}))[0]
                if tool is not None else "Hardware diagnostics are unavailable.")
    if command in {"/inspect-source", "/read-document"}:
        if not argument:
            return f"Usage: {command} <absolute path>"
        source_tool = registry.get("inspect_python_source")
        if source_tool is None:
            return "Local file tools are unavailable."
        access = source_tool.file_access
        if selected_file is not None:
            def confirms_selection(tool: str, actual: str) -> bool:
                return tool == "read_file" and os.path.normcase(actual) == os.path.normcase(selected_file)

            access = AgentFileAccess(confirm_file=confirms_selection)
        if command == "/inspect-source":
            from amane.agent.code_tools import InspectPythonSourceTool

            entries = InspectPythonSourceTool(access).execute({"file_path": argument})
            return "\n".join(
                f"Line {entry['line']} [{entry['kind']}] {entry.get('name', 'invalid syntax')}"
                for entry in entries
            ) or "No definitions or imports were found."
        from amane.integrations.local_documents import extract_local_document

        return extract_local_document(access, argument)[:10000] or "No extractable text was found."
    if command == "/read-public":
        if not argument:
            return "Usage: /read-public [--javascript|--chromium] <HTTPS URL>"
        return asyncio.run(public_page(argument))
    if command == "/read-screen":
        if os.environ.get("AMANE_EXPERIMENTAL_SCREEN_OCR") != "1":
            return "Screen OCR is disabled by default in this release. You can open a local image with the Tools menu."
        from amane.integrations.wayland_capture import read_selected_screen

        return read_selected_screen(argument or "window")[:10000] or "No readable text in the selected frame."
    raise ValueError("Unknown desktop tool.")


async def public_page(argument: str) -> str:
    from amane.browser.public_document import read_public_document

    flag, _, remainder = argument.partition(" ")
    javascript = flag == "--javascript"
    chromium = flag == "--chromium"
    url = remainder if javascript or chromium else argument
    route, text = await read_public_document(url, javascript=javascript, chromium=chromium)
    label = "chromium, offline rendering" if route.value == "chromium" else route.value
    return f"Public page excerpt ({label})\nSource: {url}\n{text}"
