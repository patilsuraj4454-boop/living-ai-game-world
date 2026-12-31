#!/usr/bin/env python3
"""Living AI Game World server (Python standard library only).

Serves the playable dashboard (the game itself) and a JSON API backed by
the NPC engine in src/living_world:

  GET  /              dashboard.html (2D canvas town game)
  GET  /health        plain liveness probe
  GET  /api/health    JSON liveness probe
  GET  /api/status    provider configured booleans only (never keys)
  GET  /api/world     full world state (NPCs, emotions, memories, quests, log)
  POST /api/chat      {"npc": "mira", "message": "..."} -> reply + state
  POST /api/tick      {"steps": 3} -> advance world (wander + gossip)
  POST /api/reset     {} -> fresh world
  POST /api/quest     {"quest_id": "...", "action": "accept"|"complete"}

World state is in-memory per process; restarting or /api/reset clears it.
Run:  python app.py            (HOST/PORT env vars, default 0.0.0.0:8000)
"""
from __future__ import annotations

import json
import logging
import os
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

from living_world import World  # noqa: E402

logging.basicConfig(level=logging.INFO, format="%(message)s")
LOGGER = logging.getLogger(__name__)


def _log(event: str, **fields) -> None:
    LOGGER.info(json.dumps({"event": event, **fields}))


WORLD = World()
WORLD_LOCK = threading.Lock()
MAX_BODY = int(os.environ.get("MAX_BODY_BYTES", "16384"))
MAX_MESSAGE = 500


class Handler(BaseHTTPRequestHandler):
    server_version = "LivingWorld/0.1"

    # -- helpers -------------------------------------------------------
    def _send_json(self, payload: dict, status: int = 200) -> None:
        body = json.dumps(payload).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _send_file(self, path: Path, content_type: str) -> None:
        if not path.is_file():
            return self._send_json({"error": "not found"}, 404)
        body = path.read_bytes()
        self.send_response(200)
        self.send_header("Content-Type", content_type)
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _read_json(self) -> dict:
        length = int(self.headers.get("Content-Length") or 0)
        if length <= 0:
            return {}
        if length > MAX_BODY:
            raise ValueError("request body too large")
        raw = self.rfile.read(length)
        try:
            data = json.loads(raw.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise ValueError(f"invalid JSON: {exc}") from exc
        if not isinstance(data, dict):
            raise ValueError("JSON body must be an object")
        return data

    def log_message(self, fmt, *args):  # route through logging
        _log("http", method=self.command, path=self.path)

    # -- routes --------------------------------------------------------
    def do_GET(self):
        path = self.path.split("?", 1)[0]
        if path in ("/", "/index.html", "/dashboard.html"):
            self._send_file(ROOT / "dashboard.html",
                            "text/html; charset=utf-8")
        elif path == "/health":
            body = b"ok\n"
            self.send_response(200)
            self.send_header("Content-Type", "text/plain")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
        elif path == "/api/health":
            with WORLD_LOCK:
                payload = {"status": "ok", "town": WORLD.town,
                           "tick": WORLD.tick_count,
                           "npcs": len(WORLD.npcs)}
            self._send_json(payload)
        elif path == "/api/status":
            with WORLD_LOCK:
                payload = WORLD.provider_status()
            self._send_json(payload)
        elif path == "/api/world":
            with WORLD_LOCK:
                payload = WORLD.state()
            self._send_json(payload)
        else:
            self._send_json({"error": f"no route for {path}"}, 404)

    def do_POST(self):
        path = self.path.split("?", 1)[0]
        try:
            data = self._read_json()
            if path == "/api/chat":
                npc = data.get("npc")
                message = data.get("message")
                if not isinstance(npc, str) or not npc.strip():
                    raise ValueError("'npc' (string id) is required")
                if not isinstance(message, str) or not message.strip():
                    raise ValueError("'message' (non-empty string) is required")
                if len(message) > MAX_MESSAGE:
                    raise ValueError(f"message exceeds {MAX_MESSAGE} chars")
                with WORLD_LOCK:
                    result = WORLD.chat(npc.strip(), message)
                _log("chat", npc=npc, intent=result["intent"],
                     confidence=result["confidence"])
                self._send_json(result)
            elif path == "/api/tick":
                steps = data.get("steps", 1)
                if not isinstance(steps, int) or not 1 <= steps <= 50:
                    raise ValueError("'steps' must be an integer 1-50")
                with WORLD_LOCK:
                    payload = WORLD.tick(steps)
                self._send_json(payload)
            elif path == "/api/reset":
                with WORLD_LOCK:
                    payload = WORLD.reset()
                self._send_json(payload)
            elif path == "/api/quest":
                quest_id, action = data.get("quest_id"), data.get("action")
                if action not in ("accept", "complete") or \
                        not isinstance(quest_id, str):
                    raise ValueError("need quest_id and action accept|complete")
                with WORLD_LOCK:
                    quest = (WORLD.quests.accept(quest_id)
                             if action == "accept"
                             else WORLD.quests.complete(quest_id))
                    payload = (None if quest is None else
                               {"quest": quest.to_dict(),
                                "quests": WORLD.quests.list()})
                if payload is None:
                    self._send_json({"error": "unknown quest"}, 404)
                else:
                    self._send_json(payload)
            else:
                self._send_json({"error": f"no route for {path}"}, 404)
        except KeyError as exc:
            self._send_json({"error": str(exc).strip("'")}, 404)
        except ValueError as exc:
            self._send_json({"error": str(exc)}, 400)
        except Exception:  # keep the game server alive on surprises
            LOGGER.exception("unhandled error")
            self._send_json({"error": "internal error"}, 500)


def main() -> None:
    host = os.environ.get("HOST", "0.0.0.0")
    port = int(os.environ.get("PORT", "8000"))
    server = ThreadingHTTPServer((host, port), Handler)
    _log("server_start", town=WORLD.town, host=host, port=port)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        _log("shutdown")


if __name__ == "__main__":
    main()
