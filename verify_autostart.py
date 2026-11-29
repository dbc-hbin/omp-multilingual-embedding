import json
import os
import re
import select
import subprocess
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from pathlib import Path
from tempfile import NamedTemporaryFile

from verify import embed


if __name__ == "__main__":
    label = f"gui/{os.getuid()}/io.omp.harrier-embeddings"
    plist = Path.home() / "Library/LaunchAgents/io.omp.harrier-embeddings.plist"
    state = subprocess.run(["launchctl", "print", label], check=True, capture_output=True, text=True, timeout=10).stdout
    running_pid = re.search(r"\bpid = (\d+)", state)
    with closing(select.kqueue()) as watcher:
        if running_pid:
            event = select.kevent(
                int(running_pid[1]), filter=select.KQ_FILTER_PROC,
                flags=select.KQ_EV_ADD | select.KQ_EV_ONESHOT, fflags=select.KQ_NOTE_EXIT,
            )
            watcher.control([event], 0, 0)
        subprocess.run(["launchctl", "bootout", label], check=True, timeout=15)
        if running_pid:
            events = watcher.control(None, 1, 15)
            assert events and events[0].ident == int(running_pid[1]), "Server did not exit"
    subprocess.run(["launchctl", "bootstrap", f"gui/{os.getuid()}", str(plist)], check=True, timeout=15)
    before = subprocess.run(["launchctl", "print", label], check=True, capture_output=True, text=True, timeout=10).stdout
    assert "state = not running" in before and "runs = 0" in before, before
    agent = subprocess.run(["omp", "config", "path"], check=True, capture_output=True, text=True, timeout=10)
    hook = Path(agent.stdout.strip()) / "extensions/omp-embeddings-autostart.ts"
    with NamedTemporaryFile(mode="w", suffix=".yml") as overlay:
        overlay.write("memory:\n  backend: off\n")
        overlay.flush()
        omp = subprocess.run(
            [
                "omp", "--mode", "rpc", "--no-ui", "--no-session", "--no-skills", "--no-rules",
                "--no-extensions", "--extension", str(hook), "--config", overlay.name,
            ],
            input='{"id":"startup-check","type":"get_state"}\n',
            check=True, capture_output=True, text=True, timeout=60,
        )
    responses = [json.loads(line) for line in omp.stdout.splitlines() if line.startswith("{")]
    assert any(response.get("id") == "startup-check" and response.get("success") is True for response in responses), omp.stdout
    started = subprocess.run(["launchctl", "print", label], check=True, capture_output=True, text=True, timeout=10).stdout
    assert "state = running" in started and "runs = 1" in started, started
    with ThreadPoolExecutor(max_workers=3) as pool:
        results = list(pool.map(embed, [["automatic startup"], ["자동 실행"], ["concurrent request"]]))
    assert all(len(vectors) == 1 for vectors, _ in results)
    after = subprocess.run(["launchctl", "print", label], check=True, capture_output=True, text=True, timeout=10).stdout
    assert "state = running" in after and "runs = 1" in after, after
    pid = re.search(r"\bpid = (\d+)", after)
    assert pid, after
    print("PASS: OMP startup activates idle server and three concurrent requests share one process; PID", pid[1])
