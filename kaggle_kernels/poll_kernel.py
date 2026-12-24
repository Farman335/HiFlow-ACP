"""Poll Kaggle kernel status and tail live SSE logs (while running) or persisted logs."""

from __future__ import annotations

import json
import queue
import sys
import threading
import time

import kaggle


def _extract_lines(raw_text: str) -> list[str]:
    out: list[str] = []
    for ln in raw_text.splitlines():
        s_ln = ln.strip().lstrip(",")
        if not s_ln:
            continue
        try:
            obj = json.loads(s_ln)
            data = str(obj.get("data", "")).rstrip()
            if data:
                out.append(f"{obj.get('stream_name', '')}: {data}")
        except Exception:
            out.append(s_ln)
    return out


def _stream_live_tail(slug: str, max_seconds: float = 8.0) -> list[str]:
    q: queue.Queue[str] = queue.Queue()
    stop_flag = threading.Event()

    def _worker() -> None:
        try:
            for ev in kaggle.api.kernels_logs_stream(slug):
                if stop_flag.is_set():
                    break
                data = str(ev.get("data", "")).rstrip()
                if data == "END_OF_LOG":
                    break
                if data:
                    stream = ev.get("stream_name", "")
                    q.put(f"{stream}: {data}" if stream else data)
        except Exception as exc:
            q.put(f"[stream note: {type(exc).__name__}: {exc}]")

    th = threading.Thread(target=_worker, daemon=True)
    th.start()
    deadline = time.monotonic() + max_seconds
    lines: list[str] = []
    last_rx = time.monotonic()
    while time.monotonic() < deadline and th.is_alive():
        try:
            lines.append(q.get(timeout=0.35))
            last_rx = time.monotonic()
        except queue.Empty:
            # Stop early once stream pauses for 1.5s after receiving existing buffered log lines
            if lines and (time.monotonic() - last_rx) >= 1.5:
                break
    while not q.empty():
        lines.append(q.get_nowait())
    stop_flag.set()
    return lines


def main() -> None:
    slug = sys.argv[1]
    tail_n = int(sys.argv[2]) if len(sys.argv) > 2 else 30
    s = None
    for attempt in range(3):
        try:
            s = kaggle.api.kernels_status(slug)
            break
        except Exception as exc:
            if attempt == 2:
                raise
            time.sleep(2.0)
    status_str = str(s.status)
    print(f"STATUS: {status_str} | FAIL: {getattr(s, 'failure_message', '')}")

    lines: list[str] = []
    if "RUNNING" in status_str:
        lines = _stream_live_tail(slug, max_seconds=8.0)
    if not lines:
        try:
            lines = _extract_lines(kaggle.api.kernels_logs(slug))
        except Exception as exc:
            print(f"LOGS_UNAVAILABLE: {type(exc).__name__}: {exc}")
            return

    print(f"LOG_LINES: {len(lines)}")
    for line in lines[-tail_n:]:
        print("  ", line)


if __name__ == "__main__":
    main()
