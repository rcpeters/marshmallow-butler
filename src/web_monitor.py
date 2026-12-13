"""Non-interfering HTTP dashboard streaming both webcams and auto-refreshing debug images."""

from __future__ import annotations

import argparse
from collections import deque
import json
import logging
import threading
import time
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import quote, unquote, urlsplit

from src.config import load_hardware_config
from src.hardware.cameras import DualCameraRig

logger = logging.getLogger(__name__)

VALID_CAMERAS = ("overhead", "wrist")
ALLOWED_IMAGE_EXTS = {".jpg", ".jpeg", ".png"}

DEFAULT_DEBUG_FILES: tuple[tuple[str, str], ...] = (
    ("last_plan_debug.png", "Overhead Plan & Fences"),
    ("wrist_servo_debug.jpg", "Wrist Centering (Pass 1)"),
    ("wrist_servo_trim_debug.jpg", "Wrist Centering (Pass 2)"),
    ("wrist_pocket_debug.jpg", "Closed-Jaw Pocket Check"),
    ("cup_measure_debug.jpg", "Cup Side Measurement"),
    ("bowl_measure_debug.jpg", "Bowl Side Measurement"),
)


def list_debug_images(debug_dir: str | Path) -> list[dict[str, Any]]:
    """Return metadata entries for existing debug images in `debug_dir`."""
    root = Path(debug_dir)
    if not root.is_dir():
        return []

    seen: set[str] = set()
    entries: list[dict[str, Any]] = []

    def _add_entry(path: Path, label: str) -> None:
        try:
            if not path.is_file():
                return
            st = path.stat()
        except OSError:
            return
        mtime_ms = int(st.st_mtime * 1000)
        name = path.name
        seen.add(name)
        entries.append(
            {
                "name": name,
                "label": label,
                "mtime_ms": mtime_ms,
                "size_bytes": int(st.st_size),
                "url": f"/debug/{quote(name)}?t={mtime_ms}",
            }
        )

    for fname, label in DEFAULT_DEBUG_FILES:
        _add_entry(root / fname, label)

    extras: list[tuple[float, Path]] = []
    try:
        for child in root.iterdir():
            if (
                child.name not in seen
                and not child.name.startswith(".")
                and child.suffix.lower() in ALLOWED_IMAGE_EXTS
                and child.is_file()
            ):
                extras.append((child.stat().st_mtime, child))
    except OSError:
        extras = []

    for _mtime, child in sorted(extras, key=lambda item: (-item[0], item[1].name)):
        _add_entry(child, child.name)

    return entries


_DASHBOARD_HTML = """<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>SO-101 Camera &amp; Debug Monitor</title>
  <style>
    :root {
      color-scheme: dark;
      --bg: #0f1318;
      --panel: #171d24;
      --border: #2a3441;
      --text: #e6edf3;
      --muted: #8b949e;
      --accent: #3fb950;
      --btn: #232b35;
    }
    * { box-sizing: border-box; }
    body {
      margin: 0;
      padding: 18px 22px 36px;
      background: var(--bg);
      color: var(--text);
      font-family: system-ui, -apple-system, Segoe UI, Roboto, sans-serif;
    }
    header {
      display: flex;
      flex-wrap: wrap;
      align-items: center;
      justify-content: space-between;
      gap: 12px;
      margin-bottom: 18px;
      padding-bottom: 12px;
      border-bottom: 1px solid var(--border);
    }
    h1 { margin: 0; font-size: 1.2rem; font-weight: 600; }
    .controls { display: flex; align-items: center; gap: 10px; flex-wrap: wrap; }
    .status { font-size: 0.85rem; color: var(--muted); display: flex; align-items: center; gap: 6px; }
    .dot { width: 9px; height: 9px; border-radius: 50%; background: var(--accent); display: inline-block; }
    .dot.paused { background: #d29922; }
    button, a.btn {
      background: var(--btn);
      color: var(--text);
      border: 1px solid var(--border);
      border-radius: 6px;
      padding: 6px 11px;
      font-size: 0.85rem;
      cursor: pointer;
      text-decoration: none;
    }
    button:hover, a.btn:hover { border-color: #58a6ff; }
    h2 { margin: 20px 0 10px; font-size: 1rem; color: #c9d1d9; font-weight: 600; }
    .grid-cams {
      display: grid;
      grid-template-columns: repeat(auto-fit, minmax(360px, 1fr));
      gap: 14px;
    }
    .grid-debug {
      display: grid;
      grid-template-columns: repeat(auto-fit, minmax(280px, 1fr));
      gap: 14px;
    }
    .card {
      background: var(--panel);
      border: 1px solid var(--border);
      border-radius: 10px;
      overflow: hidden;
      display: flex;
      flex-direction: column;
    }
    .card-head {
      display: flex;
      align-items: center;
      justify-content: space-between;
      padding: 9px 12px;
      border-bottom: 1px solid var(--border);
      font-size: 0.9rem;
      font-weight: 600;
    }
    .meta { font-size: 0.78rem; color: var(--muted); font-weight: 400; }
    .frame-wrap {
      background: #090c10;
      display: flex;
      align-items: center;
      justify-content: center;
      min-height: 210px;
    }
    .frame-wrap img {
      width: 100%;
      height: auto;
      display: block;
      object-fit: contain;
      cursor: zoom-in;
    }
    .empty { color: var(--muted); padding: 24px; font-size: 0.9rem; }
    .transcript-card { margin-bottom: 14px; }
    .transcript-log {
      background: #090c10;
      padding: 8px 12px;
      font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
      font-size: 0.88rem;
      line-height: 1.45;
      height: calc(6 * 1.45em + 16px);
      overflow-y: auto;
    }
    .log-line {
      display: flex;
      align-items: baseline;
      gap: 8px;
      white-space: pre-wrap;
      word-break: break-word;
    }
    .badge {
      display: inline-block;
      min-width: 48px;
      text-align: center;
      font-size: 0.72rem;
      font-weight: 700;
      padding: 1px 6px;
      border-radius: 4px;
      letter-spacing: 0.03em;
    }
    .badge.heard { background: rgba(88, 166, 255, 0.18); color: #58a6ff; }
    .badge.say { background: rgba(63, 185, 80, 0.18); color: #3fb950; }
    .log-time { color: var(--muted); font-size: 0.78rem; flex-shrink: 0; }
    .log-text { color: var(--text); }
    .modal {
      position: fixed;
      inset: 0;
      background: rgba(0, 0, 0, 0.86);
      display: none;
      align-items: center;
      justify-content: center;
      padding: 20px;
      z-index: 50;
    }
    .modal.open { display: flex; }
    .modal img { max-width: 96vw; max-height: 92vh; border-radius: 8px; }
  </style>
</head>
<body>
  <header>
    <div>
      <h1>SO-101 Camera &amp; Debug Monitor</h1>
      <div class="status"><span id="statusDot" class="dot"></span><span id="statusText">Live preview</span></div>
    </div>
    <div class="controls">
      <button id="toggleBtn" type="button">Pause Streams</button>
      <button id="refreshDebugBtn" type="button">Refresh Debug</button>
    </div>
  </header>

  <section class="card transcript-card">
    <div class="card-head">
      <span>Butler Hearing &amp; Speech</span>
      <span class="meta"><span class="badge heard">HEARD</span> <span class="badge say">SAYS</span></span>
    </div>
    <div id="transcriptLog" class="transcript-log">
      <div class="empty" style="padding:4px 0;">Waiting for speech or commands...</div>
    </div>
  </section>

  <section class="grid-cams">
    <div class="card">
      <div class="card-head">
        <span>Overhead Camera</span>
        <a class="btn" href="/snapshot/overhead" target="_blank" rel="noopener">Snapshot</a>
      </div>
      <div class="frame-wrap">
        <img id="cam-overhead" src="/stream/overhead" alt="Overhead camera feed" />
      </div>
    </div>
    <div class="card">
      <div class="card-head">
        <span>Wrist Camera</span>
        <a class="btn" href="/snapshot/wrist" target="_blank" rel="noopener">Snapshot</a>
      </div>
      <div class="frame-wrap">
        <img id="cam-wrist" src="/stream/wrist" alt="Wrist camera feed" />
      </div>
    </div>
  </section>

  <h2>Latest Debug Images</h2>
  <section id="debugGrid" class="grid-debug">
    <div class="empty">Waiting for debug images...</div>
  </section>

  <div id="modal" class="modal" title="Click to close">
    <img id="modalImg" src="" alt="Enlarged preview" />
  </div>

  <script>
    const overImg = document.getElementById('cam-overhead');
    const wristImg = document.getElementById('cam-wrist');
    const toggleBtn = document.getElementById('toggleBtn');
    const refreshDebugBtn = document.getElementById('refreshDebugBtn');
    const statusDot = document.getElementById('statusDot');
    const statusText = document.getElementById('statusText');
    const transcriptLog = document.getElementById('transcriptLog');
    const debugGrid = document.getElementById('debugGrid');
    const modal = document.getElementById('modal');
    const modalImg = document.getElementById('modalImg');

    let paused = false;
    const knownMtimes = new Map();

    function openModal(src) {
      if (!src) return;
      modalImg.src = src;
      modal.classList.add('open');
    }
    modal.addEventListener('click', () => {
      modal.classList.remove('open');
      modalImg.src = '';
    });
    overImg.addEventListener('click', () => openModal('/snapshot/overhead?t=' + Date.now()));
    wristImg.addEventListener('click', () => openModal('/snapshot/wrist?t=' + Date.now()));

    toggleBtn.addEventListener('click', () => {
      paused = !paused;
      if (paused) {
        overImg.src = '/snapshot/overhead?t=' + Date.now();
        wristImg.src = '/snapshot/wrist?t=' + Date.now();
        toggleBtn.textContent = 'Resume Streams';
        statusDot.classList.add('paused');
        statusText.textContent = 'Streams paused';
      } else {
        overImg.src = '/stream/overhead?t=' + Date.now();
        wristImg.src = '/stream/wrist?t=' + Date.now();
        toggleBtn.textContent = 'Pause Streams';
        statusDot.classList.remove('paused');
        statusText.textContent = 'Live preview';
      }
    });

    function formatTime(ms) {
      return new Date(ms).toLocaleTimeString();
    }

    async function pollDebugImages() {
      try {
        const res = await fetch('/api/debug-images', { cache: 'no-store' });
        if (!res.ok) return;
        const data = await res.json();
        const images = data.images || [];
        if (images.length === 0) {
          knownMtimes.clear();
          debugGrid.innerHTML = '<div class="empty">No debug images saved in data/ yet.</div>';
          return;
        }
        const names = images.map(i => i.name).join('|');
        const prevNames = debugGrid.dataset.names || '';
        if (names !== prevNames) {
          debugGrid.dataset.names = names;
          knownMtimes.clear();
          debugGrid.innerHTML = '';
          for (const item of images) {
            const card = document.createElement('div');
            card.className = 'card';
            card.dataset.name = item.name;
            const head = document.createElement('div');
            head.className = 'card-head';
            const title = document.createElement('span');
            title.textContent = item.label;
            const meta = document.createElement('span');
            meta.className = 'meta';
            meta.textContent = formatTime(item.mtime_ms);
            head.append(title, meta);
            const wrap = document.createElement('div');
            wrap.className = 'frame-wrap';
            const img = document.createElement('img');
            img.alt = item.label;
            img.src = item.url;
            img.addEventListener('click', () => openModal(img.src));
            wrap.appendChild(img);
            card.append(head, wrap);
            debugGrid.appendChild(card);
            knownMtimes.set(item.name, item.mtime_ms);
          }
          return;
        }
        for (const item of images) {
          if (knownMtimes.get(item.name) !== item.mtime_ms) {
            knownMtimes.set(item.name, item.mtime_ms);
            const card = Array.from(debugGrid.children).find(el => el.dataset.name === item.name);
            if (card) {
              const img = card.querySelector('img');
              const meta = card.querySelector('.meta');
              if (img) img.src = item.url;
              if (meta) meta.textContent = formatTime(item.mtime_ms);
            }
          }
        }
      } catch (_err) {
        // Ignore transient polling failures
      }
    }

    refreshDebugBtn.addEventListener('click', pollDebugImages);
    pollDebugImages();
    setInterval(pollDebugImages, 2000);

    let lastSeq = -1;
    async function pollTranscript() {
      try {
        const res = await fetch('/api/transcript', { cache: 'no-store' });
        if (!res.ok) return;
        const data = await res.json();
        const entries = data.entries || [];
        if (entries.length === 0) {
          if (lastSeq !== 0) {
            lastSeq = 0;
            transcriptLog.innerHTML = '<div class="empty" style="padding:4px 0;">Waiting for speech or commands...</div>';
          }
          return;
        }
        const newestSeq = entries[entries.length - 1].seq;
        if (newestSeq === lastSeq) return;
        lastSeq = newestSeq;
        transcriptLog.innerHTML = '';
        for (const item of entries) {
          const row = document.createElement('div');
          row.className = 'log-line';
          const badge = document.createElement('span');
          badge.className = 'badge ' + (item.kind === 'heard' ? 'heard' : 'say');
          badge.textContent = item.kind === 'heard' ? 'HEARD' : 'SAYS';
          const ts = document.createElement('span');
          ts.className = 'log-time';
          ts.textContent = formatTime(item.ts_ms);
          const msg = document.createElement('span');
          msg.className = 'log-text';
          msg.textContent = item.text;
          row.append(badge, ts, msg);
          transcriptLog.appendChild(row);
        }
        transcriptLog.scrollTop = transcriptLog.scrollHeight;
      } catch (_err) {
        // Ignore transient polling failures
      }
    }
    pollTranscript();
    setInterval(pollTranscript, 1000);
  </script>
</body>
</html>
"""


class _ReusableThreadingHTTPServer(ThreadingHTTPServer):
    allow_reuse_address = True
    daemon_threads = True


class WebMonitorServer:
    """Thread-safe, non-blocking HTTP server for live webcam streams and debug images."""

    def __init__(self, cameras: Any, cfg: dict[str, Any] | None = None) -> None:
        c = cfg or {}
        self.cameras = cameras
        self.enabled = bool(c.get("enabled", True))
        self.host = str(c.get("host", "0.0.0.0") or "0.0.0.0")
        self.port = int(c.get("port", 8080))
        self.fps = max(0.5, min(20.0, float(c.get("fps", 8.0))))
        self.jpeg_quality = max(30, min(95, int(c.get("jpeg_quality", 75))))
        max_w = c.get("max_width", 640)
        self.max_width: int | None = int(max_w) if max_w is not None and int(max_w) > 0 else None
        self.debug_dir = Path(str(c.get("debug_dir", "data")))
        self.max_stream_clients = max(1, int(c.get("max_stream_clients", 4)))

        self.bound_port: int | None = None
        self._stop_event = threading.Event()
        self._server: _ReusableThreadingHTTPServer | None = None
        self._thread: threading.Thread | None = None
        self._stream_lock = threading.Lock()
        self._active_streams: dict[str, int] = {cam: 0 for cam in VALID_CAMERAS}
        self._transcript_lock = threading.Lock()
        self._transcript: deque[dict[str, Any]] = deque(
            maxlen=max(6, int(c.get("max_transcript_entries", 50)))
        )
        self._transcript_seq = 0

    def record_event(self, kind: str, text: str) -> None:
        """Append a heard/spoken line to the transcript ring buffer."""
        msg = str(text).strip()
        if not msg:
            return
        with self._transcript_lock:
            self._transcript_seq += 1
            self._transcript.append(
                {
                    "seq": self._transcript_seq,
                    "kind": kind,
                    "text": msg,
                    "ts_ms": int(time.time() * 1000),
                }
            )

    def record_heard(self, text: str) -> None:
        """Record a phrase heard by Whisper ASR or typed into CLI."""
        self.record_event("heard", text)

    def record_say(self, text: str) -> None:
        """Record a phrase the butler is about to speak."""
        self.record_event("say", text)

    def get_transcript(self) -> list[dict[str, Any]]:
        """Return buffered transcript entries oldest-to-newest."""
        with self._transcript_lock:
            return list(self._transcript)

    def __enter__(self) -> WebMonitorServer:
        self.start()
        return self

    def __exit__(self, *_exc: object) -> None:
        self.stop()

    def _capture_preview_jpeg(self, cam_name: str) -> bytes | None:
        frame = self.cameras.capture_preview(cam_name)
        if frame is None:
            return None
        return DualCameraRig.encode_jpeg(frame, quality=self.jpeg_quality, max_width=self.max_width)

    def _acquire_stream_slot(self, cam_name: str) -> bool:
        with self._stream_lock:
            cur = self._active_streams.get(cam_name, 0)
            if cur >= self.max_stream_clients:
                return False
            self._active_streams[cam_name] = cur + 1
            return True

    def _release_stream_slot(self, cam_name: str) -> None:
        with self._stream_lock:
            self._active_streams[cam_name] = max(0, self._active_streams.get(cam_name, 1) - 1)

    def _make_handler(self) -> type[BaseHTTPRequestHandler]:
        monitor = self

        class _Handler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
                logger.debug("WebMonitor HTTP: " + format, *args)

            def _send_bytes(
                self,
                body: bytes,
                *,
                status: HTTPStatus = HTTPStatus.OK,
                content_type: str = "text/plain; charset=utf-8",
            ) -> None:
                self.send_response(status)
                self.send_header("Content-Type", content_type)
                self.send_header("Content-Length", str(len(body)))
                self.send_header("Cache-Control", "no-store")
                self.end_headers()
                self.wfile.write(body)

            def _send_json(self, payload: dict[str, Any], *, status: HTTPStatus = HTTPStatus.OK) -> None:
                raw = json.dumps(payload).encode("utf-8")
                self._send_bytes(raw, status=status, content_type="application/json")

            def _serve_debug_file(self, raw_rel: str) -> None:
                name = unquote(raw_rel)
                if not name or "/" in name or "\\" in name or ".." in name or Path(name).name != name:
                    self._send_json({"error": "invalid_filename"}, status=HTTPStatus.BAD_REQUEST)
                    return
                ext = Path(name).suffix.lower()
                if ext not in ALLOWED_IMAGE_EXTS:
                    self._send_json({"error": "unsupported_extension"}, status=HTTPStatus.BAD_REQUEST)
                    return
                root = monitor.debug_dir.resolve()
                target = (root / name).resolve()
                if target.parent != root:
                    self._send_json({"error": "invalid_path"}, status=HTTPStatus.BAD_REQUEST)
                    return
                if not target.is_file():
                    self._send_json({"error": "not_found"}, status=HTTPStatus.NOT_FOUND)
                    return
                ctype = "image/png" if ext == ".png" else "image/jpeg"
                self._send_bytes(target.read_bytes(), content_type=ctype)

            def _serve_stream(self, cam_name: str) -> None:
                if not monitor._acquire_stream_slot(cam_name):
                    self._send_json({"error": "too_many_stream_clients"}, status=HTTPStatus.SERVICE_UNAVAILABLE)
                    return
                interval_s = 1.0 / monitor.fps
                try:
                    self.send_response(HTTPStatus.OK)
                    self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame")
                    self.send_header("Cache-Control", "no-store, no-cache, must-revalidate")
                    self.send_header("Pragma", "no-cache")
                    self.send_header("Connection", "close")
                    self.end_headers()
                    while not monitor._stop_event.is_set():
                        t0 = time.monotonic()
                        jpg = monitor._capture_preview_jpeg(cam_name)
                        if jpg is not None:
                            part_head = (
                                f"--frame\r\nContent-Type: image/jpeg\r\nContent-Length: {len(jpg)}\r\n\r\n"
                            ).encode("ascii")
                            self.wfile.write(part_head)
                            self.wfile.write(jpg)
                            self.wfile.write(b"\r\n")
                            self.wfile.flush()
                        elapsed = time.monotonic() - t0
                        remaining = max(0.01, interval_s - elapsed)
                        if monitor._stop_event.wait(remaining):
                            break
                except (BrokenPipeError, ConnectionResetError, TimeoutError, OSError):
                    pass
                finally:
                    monitor._release_stream_slot(cam_name)

            def do_GET(self) -> None:  # noqa: N802
                path = urlsplit(self.path).path
                if path == "/" or path == "/index.html":
                    self._send_bytes(_DASHBOARD_HTML.encode("utf-8"), content_type="text/html; charset=utf-8")
                    return
                if path == "/health":
                    self._send_json(
                        {
                            "status": "ok",
                            "cameras": list(VALID_CAMERAS),
                            "debug_dir": str(monitor.debug_dir),
                        }
                    )
                    return
                if path == "/api/debug-images":
                    self._send_json({"images": list_debug_images(monitor.debug_dir)})
                    return
                if path == "/api/transcript":
                    self._send_json({"entries": monitor.get_transcript()})
                    return
                if path.startswith("/debug/"):
                    self._serve_debug_file(path[len("/debug/") :])
                    return
                if path.startswith("/snapshot/"):
                    cam = path[len("/snapshot/") :]
                    if cam not in VALID_CAMERAS:
                        self._send_json({"error": "unknown_camera"}, status=HTTPStatus.NOT_FOUND)
                        return
                    jpg = monitor._capture_preview_jpeg(cam)
                    if jpg is None:
                        self._send_json({"error": "no_frame"}, status=HTTPStatus.SERVICE_UNAVAILABLE)
                        return
                    self._send_bytes(jpg, content_type="image/jpeg")
                    return
                if path.startswith("/stream/"):
                    cam = path[len("/stream/") :]
                    if cam not in VALID_CAMERAS:
                        self._send_json({"error": "unknown_camera"}, status=HTTPStatus.NOT_FOUND)
                        return
                    self._serve_stream(cam)
                    return
                self._send_json({"error": "not_found"}, status=HTTPStatus.NOT_FOUND)

        return _Handler

    def start(self) -> bool:
        """Bind the HTTP server and launch its background daemon thread."""
        if not self.enabled or self._server is not None:
            return False
        self._stop_event.clear()
        try:
            server = _ReusableThreadingHTTPServer((self.host, self.port), self._make_handler())
        except OSError as exc:
            logger.warning("Web monitor could not bind %s:%s (%s); continuing without it.", self.host, self.port, exc)
            return False
        self._server = server
        self.bound_port = int(server.server_address[1])
        self._thread = threading.Thread(
            target=server.serve_forever,
            kwargs={"poll_interval": 0.25},
            name="web-monitor-http",
            daemon=True,
        )
        self._thread.start()
        logger.info("Web monitor listening on http://%s:%d", self.host, self.bound_port)
        return True

    def stop(self) -> None:
        """Shut down active MJPEG streams and stop the HTTP server."""
        self._stop_event.set()
        server = self._server
        self._server = None
        if server is not None:
            try:
                server.shutdown()
            except Exception:
                pass
            try:
                server.server_close()
            except Exception:
                pass
        thread = self._thread
        self._thread = None
        if thread is not None and thread.is_alive():
            thread.join(timeout=2.0)


def main() -> None:
    parser = argparse.ArgumentParser(description="Standalone webcam + debug image HTTP monitor")
    parser.add_argument("--config", default="config/hardware.yaml")
    parser.add_argument("--host", default=None)
    parser.add_argument("--port", type=int, default=None)
    parser.add_argument("--debug-dir", default=None)
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")
    cfg = load_hardware_config(args.config)
    wcfg = dict(cfg.get("web_monitor") or {})
    wcfg["enabled"] = True
    if args.host is not None:
        wcfg["host"] = args.host
    if args.port is not None:
        wcfg["port"] = args.port
    if args.debug_dir is not None:
        wcfg["debug_dir"] = args.debug_dir

    with DualCameraRig(cfg["cameras"]) as cameras:
        monitor = WebMonitorServer(cameras, wcfg)
        if not monitor.start():
            raise SystemExit(1)
        try:
            while True:
                time.sleep(0.5)
        except KeyboardInterrupt:
            pass
        finally:
            monitor.stop()


if __name__ == "__main__":
    main()
