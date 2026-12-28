"""Opt-in live renderer endurance check; uses an isolated test profile."""
import json
import os
import time
from pathlib import Path
import psutil
import pytest
from PySide6.QtTest import QTest
from test_webgl_renderer import app, manager, seed_character, start, wait_until, sample

@pytest.mark.skipif(os.environ.get('AMANE_ENDURANCE') != '1', reason='explicit live endurance only')
def test_live_renderer_endurance(seed_character):
    manager = seed_character
    host, old = start(manager)
    manager.tray.character_renderer_act.trigger()
    wait_until(lambda: manager.companion.renderer is host and host.has_model)
    proc = psutil.Process()
    rows = []
    def record(phase):
        s = sample(host)
        procs = [proc] + proc.children(recursive=True)
        rss = 0
        for p in procs:
            try: rss += p.memory_info().rss
            except (psutil.NoSuchProcess, psutil.AccessDenied): pass
        mem = psutil.virtual_memory()
        rows.append({'phase': phase, 'time': time.monotonic(), 'drawn': s['drawn'],
                     'animating': s['animating'], 'tree_rss_bytes': rss,
                     'memory_available_bytes': mem.available,
                     'swap_used_bytes': psutil.swap_memory().used,
                     'cpu_percent': psutil.cpu_percent(interval=None)})
    record('active')
    for i in range(300):
        QTest.qWait(1000)
        if i % 15 == 14: record('active')
    manager.tray.character_renderer_act.trigger()
    wait_until(lambda: manager.companion.renderer is old)
    record('parked')
    for i in range(120):
        QTest.qWait(1000)
        if i % 15 == 14: record('parked')
    for i in range(10):
        manager.tray.character_renderer_act.trigger()
        wait_until(lambda: manager.companion.renderer is host)
        manager.tray.character_renderer_act.trigger()
        wait_until(lambda: manager.companion.renderer is old)
    record('parked')
    active = [r for r in rows if r['phase'] == 'active']
    parked = [r for r in rows if r['phase'] == 'parked']
    assert active[-1]['drawn'] > active[0]['drawn']
    assert all(not r['animating'] for r in parked)
    assert parked[-1]['drawn'] == parked[0]['drawn']
    output = Path(os.environ['AMANE_ENDURANCE_REPORT'])
    with output.open('x') as f: json.dump(rows, f, indent=2)
