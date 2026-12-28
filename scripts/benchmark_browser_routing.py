"""Compare approved public page readers. Browser binaries are never downloaded here."""

import argparse
import asyncio
from contextlib import asynccontextmanager, suppress
from dataclasses import dataclass
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import re
import time
from threading import Thread
from urllib.parse import urlsplit

import psutil

from amane.browser.linux_session import LinuxBrowserSession
from amane.browser.obscura import ObscuraTextReader
from amane.browser.public_document import http_page_text
from amane.discovery.base import DiscoverySecurityError
from amane.discovery.lever import LeverJobSourceProvider
from amane.discovery.models import SearchCriteria
from amane.discovery.network import validate_target_url
from amane.discovery.normalizer import JobNormalizer


@dataclass(frozen=True)
class Workload:
    purpose: str
    url: str
    marker: str

    @property
    def host(self):
        return urlsplit(self.url).hostname


def current_job():
    rows = LeverJobSourceProvider().discover_jobs("aledade", SearchCriteria(limit=3))
    for raw in rows:
        job = JobNormalizer().normalize(raw)
        url = urlsplit(job.canonical_url)
        if url.scheme == "https" and url.hostname == "jobs.lever.co" and job.title:
            return Workload("career", job.canonical_url, job.title)
    raise RuntimeError("The public source did not return a compatible benchmark posting.")


async def http_text(workload):
    return await http_page_text(workload.url, {workload.host})


@asynccontextmanager
async def chromium_reader(workload, executable):
    started = time.monotonic()
    async with LinuxBrowserSession(str(executable), headless=True, block_service_workers=True) as page:
        startup_seconds = time.monotonic() - started
        async def allow_request(route):
            target = urlsplit(route.request.url)
            if (route.request.method != "GET" or target.hostname != workload.host
                    or target.scheme != "https" or target.port not in (None, 443)):
                await route.abort()
                return
            try:
                validate_target_url(route.request.url, {workload.host}, allow_dns_resolution=False)
            except (DiscoverySecurityError, ValueError):
                await route.abort()
                return
            await route.continue_()

        await page.context.route("**/*", allow_request)
        async def read():
            response = await page.goto(workload.url, wait_until="domcontentloaded", timeout=12000)
            if response is None or not response.ok:
                raise RuntimeError("Public browser navigation did not return a successful response.")
            return await page.locator("body").inner_text(timeout=5000)

        yield read, startup_seconds


def normalize(text):
    return re.sub(r"\s+", " ", text).strip().casefold()


async def measure(workload, route, operation, iteration):
    process = psutil.Process()
    peak = 0
    peak_pss = 0
    initial_cpu = {}
    observed_cpu = {}
    sample_started = time.time()

    def snapshot():
        nonlocal peak, peak_pss
        total = 0
        total_pss = 0
        for entry in [process, *process.children(recursive=True)]:
            with suppress(psutil.Error):
                pid = (entry.pid, entry.create_time())
                times = entry.cpu_times()
                cpu = times.user + times.system
                initial_cpu.setdefault(pid, cpu if pid[1] < sample_started else 0)
                observed_cpu[pid] = cpu - initial_cpu[pid]
                total += entry.memory_info().rss
                if hasattr(entry, "memory_full_info"):
                    total_pss += getattr(entry.memory_full_info(), "pss", 0)
        peak = max(peak, total)
        peak_pss = max(peak_pss, total_pss)

    async def sample():
        while True:
            snapshot()
            await asyncio.sleep(.025)

    snapshot()
    sampler = asyncio.create_task(sample())
    started = time.monotonic()
    result = {"route": route, "workload": workload.purpose, "iteration": iteration, "url": workload.url}
    try:
        text = await operation()
        result["expected_marker_found"] = normalize(workload.marker) in normalize(text)
        result["text_chars"] = len(text)
    except Exception as exc:
        result["error"] = type(exc).__name__
    finally:
        snapshot()
        sampler.cancel()
        with suppress(asyncio.CancelledError):
            await sampler
        result["elapsed_seconds"] = round(time.monotonic() - started, 3)
        result["process_tree_peak_sum_rss_mib"] = round(peak / 1024**2, 2)
        result["process_tree_peak_sum_pss_mib"] = round(peak_pss / 1024**2, 2)
        result["sampled_tree_cpu_seconds"] = round(sum(observed_cpu.values()), 3)
    return result


async def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--obscura", type=Path, help="Previously approved, locally installed binary")
    parser.add_argument("--chromium", type=Path, help="Previously approved, locally installed Chromium executable")
    parser.add_argument("--runs", type=int, choices=(1, 2, 3), default=2)
    args = parser.parse_args()
    workloads = [
        await asyncio.to_thread(current_job),
        Workload("research", "https://docs.python.org/3/library/asyncio.html", "asynchronous I/O"),
    ]
    for workload in workloads:
        readers = {"http": lambda: http_text(workload)}
        if args.obscura:
            reader = ObscuraTextReader(args.obscura, {workload.host})
            readers["obscura"] = lambda: reader.fetch(workload.url)
        for route, operation in readers.items():
            for iteration in range(1, args.runs + 1):
                row = await measure(workload, route, operation, iteration)
                row["session"] = "new_request"
                print(json.dumps(row), flush=True)
        if args.chromium:
            await measure_chromium(workload, args.chromium, args.runs)
    if args.chromium:
        print(json.dumps(await chromium_fixture(args.chromium)), flush=True)


async def measure_chromium(workload, executable, runs):
    async with chromium_reader(workload, executable) as (read, startup):
        for iteration in range(1, runs + 1):
            row = await measure(workload, "chromium", read, iteration)
            row["session"] = "cold_profile" if iteration == 1 else "reused_profile"
            if iteration == 1:
                row["startup_seconds"] = round(startup, 3)
            print(json.dumps(row), flush=True)


async def chromium_fixture(executable):
    """Exercise real JavaScript, an upload and owned-process loss with synthetic data."""
    from playwright._impl._errors import TargetClosedError

    payload = b"Disposable Amane resume fixture."
    html = """<!doctype html><div id="content"></div><script>
    document.querySelector('#content').innerHTML = `
      <form><label>Name <input name="name" required></label>
      <label>Resume <input type="file" name="resume" required></label>
      <button>Submit test</button></form><output></output>`;
    document.querySelector('form').onsubmit = async (event) => {
      event.preventDefault();
      const reply = await fetch('/submit', {method: 'POST', body: new FormData(event.target)});
      document.querySelector('output').textContent = await reply.text();
    };
    </script>"""
    submitted = []

    class FixtureHandler(BaseHTTPRequestHandler):
        def log_message(self, *_):
            pass

        def reply(self, body, content_type="text/plain"):
            self.send_response(200)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            if self.path == "/":
                self.reply(html.encode(), "text/html")
            else:
                self.send_error(404)

        def do_POST(self):
            length = int(self.headers.get("Content-Length", "0"))
            if self.path != "/submit" or not 0 < length < 8192:
                self.send_error(400)
                return
            submitted.append(self.rfile.read(length))
            self.reply(b"Fixture received.")

    server = ThreadingHTTPServer(("127.0.0.1", 0), FixtureHandler)
    fixture = f"http://127.0.0.1:{server.server_port}"

    async def open_form(page):
        async def intercept(route):
            if route.request.url.startswith(fixture + "/"):
                await route.continue_()
            else:
                await route.abort()
        await page.context.route("**/*", intercept)
        await page.goto(fixture, timeout=5000)
        await page.get_by_label("Resume").wait_for(timeout=5000)

    def owned_browser():
        candidates = []
        for process in psutil.Process().children(recursive=True):
            with suppress(psutil.Error):
                args = process.cmdline()
                if "--remote-debugging-pipe" not in args or any(arg.startswith("--type=") for arg in args):
                    continue
                if Path(process.exe()).resolve() == executable.resolve() and any(
                    arg.startswith("--user-data-dir=") and Path(arg.split("=", 1)[1]).name.startswith("amane-chromium-")
                    for arg in args
                ):
                    candidates.append(process)
        if len(candidates) != 1:
            raise RuntimeError("Expected exactly one owned disposable Chromium browser.")
        return candidates[0]

    fixture_thread = Thread(target=server.serve_forever, daemon=True)
    fixture_thread.start()
    try:
        session = LinuxBrowserSession(str(executable), headless=True, block_service_workers=True)
        async with session as page:
            await open_form(page)
            page.set_default_timeout(5000)
            await page.get_by_label("Name").fill("Synthetic applicant")
            await page.get_by_label("Resume").set_input_files({
                "name": "test-resume.txt", "mimeType": "text/plain", "buffer": payload,
            })
            await page.get_by_role("button", name="Submit test").click()
            await page.get_by_text("Fixture received.").wait_for(timeout=5000)
            assert len(submitted) == 1 and b"Synthetic applicant" in submitted[0]
            assert b'test-resume.txt' in submitted[0] and payload in submitted[0]
            browser_process = owned_browser()
            browser_process.kill()
            await asyncio.to_thread(browser_process.wait, 4)
            async with asyncio.timeout(4):
                try:
                    await page.evaluate("document.readyState")
                except TargetClosedError:
                    pass
                else:
                    raise RuntimeError("Chromium did not report loss of the killed target.")
        async with session as page:
            await open_form(page)
    finally:
        server.shutdown()
        server.server_close()
        fixture_thread.join(timeout=2)
    return {"fixture": "disposable_chromium", "dynamic_form": True, "synthetic_upload": True,
            "owned_crash_detected": True, "fresh_session_recovered": True}


if __name__ == "__main__":
    asyncio.run(main())
