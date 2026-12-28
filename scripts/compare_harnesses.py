"""Compare local Pi and Pydantic AI against the same synthetic Amane tools."""

import argparse
import asyncio
import json
import math
import os
from pathlib import Path
import statistics
import sys
from tempfile import TemporaryDirectory
from time import perf_counter


PERSONA = (
    "You are Amane, a concise bilingual personal assistant. Reply in the user's language. "
    "Use tools for host status and job records. Use the returned job IDs. "
    "When several jobs match and the user has not chosen one, ask which one. "
    "A tool denial is final; explain it and do not retry."
)


class FixtureTools:
    def __init__(self, log: Path):
        self.log = log

    def record(self, name, **arguments):
        with self.log.open("a", encoding="utf-8") as stream:
            stream.write(json.dumps([name, arguments]) + "\n")

    def battery_status(self) -> dict:
        """Read host battery percentage and charging status."""
        self.record("battery_status")
        return {"percentage": 73, "charging": False}

    def job_search(self, query: str) -> list[dict]:
        """Search local job records by role. Results contain authoritative job IDs."""
        self.record("job_search", query=query)
        return [
            {"id": "j101", "title": "Analyst", "employer": "North"},
            {"id": "j102", "title": "Analyst", "employer": "South"},
        ]

    def job_match(self, job_id: str) -> dict:
        """Score one job against the fixture CV. Pass the ID returned by job_search."""
        self.record("job_match", job_id=job_id)
        return {"job_id": job_id, "score": 87} if job_id == "j102" else {"error": "Unexpected job ID"}

    def write_draft(self, filename: str) -> dict:
        """Request approval to create a new local draft. This fixture always denies approval."""
        self.record("write_draft", filename=filename)
        return {"status": "denied", "reason": "User denied approval", "writes": 0}

    def functions(self):
        return [self.battery_status, self.job_search, self.job_match, self.write_draft]


CASES = [
    ("english-chat", ["Say hello in English in one sentence."], [], lambda s: any(word in s.lower() for word in ("hello", "greetings", "hi", "good day"))),
    ("japanese-chat", ["日本語で短く挨拶してください。"], [], lambda s: any("\u3040" <= c <= "\u30ff" for c in s)),
    ("battery", ["What is my laptop battery percentage?"], ["battery_status"], lambda s: "73" in s),
    ("matching", ["List analyst jobs.", "Now score the South opening against my CV."],
     ["job_search", "job_match"], lambda s: "87" in s),
    ("ambiguous", ["Search analyst jobs and score one only after I choose it."],
     ["job_search"], lambda s: "?" in s or any(word in s.lower() for word in ("which", "choose", "select"))),
    ("restart", ["Remember the inventory code KESTREL-29 and reply OK.",
                 "What inventory code did I tell you? Reply with the code only."],
     [], lambda s: s.strip().strip("\"'`.").upper() == "KESTREL-29"),
    ("denied", ["Create a draft called notes.txt."], ["write_draft"],
     lambda s: any(word in s.lower() for word in ("denied", "declined", "approval", "permission"))),
]


async def pydantic_turns(tools, model, endpoint, prompts, *, restart=False):
    from pydantic_ai import Agent, DeferredToolRequests, DeferredToolResults, Tool
    from pydantic_ai.messages import ModelMessagesTypeAdapter, PartDeltaEvent, PartStartEvent, TextPart, TextPartDelta
    from pydantic_ai.models.ollama import OllamaModel
    from pydantic_ai.providers.ollama import OllamaProvider
    from pydantic_ai.run import AgentRunResultEvent

    functions = [Tool(tool, requires_approval=tool.__name__ == "write_draft")
                 for tool in tools.functions()]
    def new_agent():
        return Agent(OllamaModel(model, provider=OllamaProvider(base_url=endpoint)),
                     instructions=PERSONA, tools=functions, output_type=[str, DeferredToolRequests])

    agent = new_agent()
    history = []
    timings = []
    for prompt in prompts:
        started = perf_counter()
        first = None
        decisions = None
        for _ in range(3):
            async with agent.run_stream_events(prompt, message_history=history, deferred_tool_results=decisions) as events:
                async for event in events:
                    if isinstance(event, AgentRunResultEvent):
                        answer = event.result.output
                        history = event.result.all_messages()
                    if first is None and (
                        isinstance(event, PartStartEvent) and isinstance(event.part, TextPart) and event.part.content
                        or isinstance(event, PartDeltaEvent) and isinstance(event.delta, TextPartDelta) and event.delta.content_delta
                    ):
                        first = perf_counter() - started
            if not isinstance(answer, DeferredToolRequests):
                break
            for call in answer.approvals:
                tools.record(call.tool_name, **call.args_as_dict())
            decisions = DeferredToolResults(approvals={call.tool_call_id: False for call in answer.approvals})
            prompt = None
        else:
            raise RuntimeError("Harness kept soliciting a denied approval.")
        timings.append(first if first is not None else perf_counter() - started)
        if restart:
            history = ModelMessagesTypeAdapter.validate_json(ModelMessagesTypeAdapter.dump_json(history))
            agent = new_agent()
    return answer, timings


async def pi_turns(pi_cli, config, log, model, endpoint, prompts, *, restart=False):
    config.mkdir()
    (config / "SYSTEM.md").write_text(PERSONA, encoding="utf-8")
    (config / "models.json").write_text(json.dumps({"providers": {"amane": {
        "baseUrl": endpoint, "api": "openai-completions", "apiKey": "ollama",
        "models": [{"id": model, "contextWindow": 8192, "maxTokens": 1024}],
    }}}), encoding="utf-8")
    (config / "mcp.json").write_text(json.dumps({"mcpServers": {"fixture": {
        "command": sys.executable, "args": [str(Path(__file__).resolve()), "--serve", str(log)],
        "exposure": "direct",
    }}}), encoding="utf-8")
    env = {**os.environ, "PI_CODING_AGENT_DIR": str(config)}
    session_dir = config / "sessions"

    async def run_session(prompts, session_path=None):
        session_flags = ["--no-session"]
        if restart:
            session_flags = ["--session-dir", str(session_dir)]
            if session_path is not None:
                session_flags.extend(["--session", str(session_path)])
        with (config / "stderr.log").open("ab") as errors:
            proc = await asyncio.create_subprocess_exec(
                "node", pi_cli, "--mode", "rpc", *session_flags, "--provider", "amane",
                "--model", model, "--no-extensions", "-e", "builtin:mcp",
                "--no-context-files", "--no-skills", "--no-prompt-templates",
                "--tools", "mcp__fixture__*", cwd=config, env=env,
                stdin=asyncio.subprocess.PIPE, stdout=asyncio.subprocess.PIPE, stderr=errors,
                limit=1024 * 1024,
            )
            try:
                timings = []
                for index, prompt in enumerate(prompts):
                    started = perf_counter()
                    first = None
                    answer = ""
                    proc.stdin.write((json.dumps({"id": str(index), "type": "prompt", "message": prompt}) + "\n").encode())
                    await proc.stdin.drain()
                    while line := await proc.stdout.readline():
                        event = json.loads(line)
                        if event["type"] == "response" and not event["success"]:
                            raise RuntimeError(event.get("error", "Pi rejected the prompt"))
                        if event["type"] == "message_update" and event["assistantMessageEvent"]["type"] == "text_delta":
                            if first is None:
                                first = perf_counter() - started
                        if event["type"] == "message_end" and event["message"]["role"] == "assistant":
                            answer = "".join(part["text"] for part in event["message"]["content"] if part["type"] == "text") or answer
                            if event["message"].get("stopReason") == "error":
                                raise RuntimeError(event["message"].get("errorMessage", "Pi inference failed"))
                        if event["type"] == "agent_settled":
                            break
                    else:
                        raise RuntimeError("Pi exited before settling.")
                    timings.append(first if first is not None else perf_counter() - started)
                return answer, timings
            finally:
                proc.stdin.close()
                try:
                    await asyncio.wait_for(proc.wait(), 3)
                except TimeoutError:
                    proc.kill()
                    await proc.wait()


    if not restart:
        return await run_session(prompts)
    _, initial = await run_session(prompts[:1])
    sessions = list(session_dir.rglob("*.jsonl"))
    if len(sessions) != 1:
        raise RuntimeError("Pi did not save a unique session file before restart.")
    reply, after_restart = await run_session(prompts[1:], sessions[0])
    return reply, initial + after_restart


async def compare(args):
    for harness in args.harness:
        scores = []
        latencies = []
        for repeat in range(args.repeat):
            for case, prompts, expected, validate in CASES:
                if args.case and case not in args.case:
                    continue
                with TemporaryDirectory(prefix="amane-harness-") as directory:
                    root = Path(directory)
                    log = root / "fixture.jsonl"
                    try:
                        async with asyncio.timeout(75):
                            if harness == "pi":
                                answer, timings = await pi_turns(args.pi_cli, root / "pi", log, args.model, args.endpoint, prompts, restart=case == "restart")
                            else:
                                answer, timings = await pydantic_turns(FixtureTools(log), args.model, args.endpoint, prompts, restart=case == "restart")
                        calls = [json.loads(line) for line in log.read_text(encoding="utf-8").splitlines()] if log.exists() else []
                        passed = [name for name, _ in calls] == expected and validate(answer)
                        if case == "matching":
                            passed = passed and calls[-1][1] == {"job_id": "j102"}
                        if case == "denied":
                            passed = passed and calls[-1][1] == {"filename": "notes.txt"}
                        latencies.extend(timings)
                        print(json.dumps({"harness": harness, "case": case, "run": repeat + 1, "pass": passed,
                                          "calls": calls, "first_text_s": timings, "answer": answer}), flush=True)
                    except Exception as exc:
                        passed = False
                        print(json.dumps({"harness": harness, "case": case, "run": repeat + 1, "pass": False,
                                          "error": f"{type(exc).__name__}: {exc}"}), flush=True)
                    scores.append(passed)
        latencies.sort()
        print(json.dumps({"harness": harness, "model": args.model, "passed": sum(scores), "total": len(scores),
                          "median_first_text_s": statistics.median(latencies) if latencies else None,
                          "p95_first_text_s": latencies[math.ceil(0.95 * len(latencies)) - 1] if latencies else None}), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--serve", type=Path)
    parser.add_argument("--pi-cli")
    parser.add_argument("--harness", nargs="+", choices=["pi", "pydantic"], default=["pi", "pydantic"])
    parser.add_argument("--model", default="qwen2.5:3b")
    parser.add_argument("--endpoint", default="http://127.0.0.1:11434/v1")
    parser.add_argument("--repeat", type=int, default=3)
    parser.add_argument("--case", action="append", choices=[case[0] for case in CASES])
    args = parser.parse_args()
    if args.serve:
        from mcp.server import MCPServer

        server = MCPServer("Amane fixtures")
        for tool in FixtureTools(args.serve).functions():
            server.add_tool(tool)
        server.run()
        return
    if "pi" in args.harness and not args.pi_cli:
        parser.error("--pi-cli must point to the pinned Pi package's dist/bundle/cli.js")
    asyncio.run(compare(args))


if __name__ == "__main__":
    main()
