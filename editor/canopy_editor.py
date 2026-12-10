#!/usr/bin/env python3
"""A map editor for a saved canopy world: fix what the models got wrong, after the run.

    python3 editor/canopy_editor.py WORLD_DIR [--port 8765] [--host 127.0.0.1]

Serves one page at http://HOST:PORT/ and a JSON API under /api/ that the page, or any other
client, drives. Edits change the world in memory, with undo, until /api/save writes world.yaml
and objects.bin back. A running canopy takes them with its ~/reload service; until then it
refuses to save over them. Python, not C++: a human-paced tool whose work is file edits and a web
page, run beside the robot rather than on it.
"""

from __future__ import annotations

import argparse
import hmac
import json
import re
import secrets
import struct
import sys
import traceback
import urllib.parse
from http import HTTPStatus
from http.cookies import SimpleCookie
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import TYPE_CHECKING, Any

import yaml

if TYPE_CHECKING:
    from collections.abc import Callable


from world_edits import Conflict, EditError, World
from world_files import CONFIG, HERE

#!/usr/bin/env python3
"""A map editor for a saved canopy world: fix what the models got wrong, after the run.

    python3 editor/canopy_editor.py WORLD_DIR [--port 8765] [--host 127.0.0.1]

Serves one page at http://HOST:PORT/ and a JSON API under /api/ that the page, or any other
client, drives. Edits change the world in memory, with undo, until /api/save writes world.yaml
and objects.bin back. A running canopy takes them with its ~/reload service; until then it
refuses to save over them. Python, not C++: a human-paced tool whose work is file edits and a web
page, run beside the robot rather than on it.
"""


STATIC = {
    "/": ("index.html", "text/html; charset=utf-8"),
    "/app.js": ("app.js", "text/javascript; charset=utf-8"),
    "/style.css": ("style.css", "text/css; charset=utf-8"),
}
LOOPBACK = {"127.0.0.1", "localhost"}


def handler_for(world: World) -> type[BaseHTTPRequestHandler]:
    class Handler(BaseHTTPRequestHandler):
        server_version = "canopy-editor"

        def log_message(self, fmt: str, *args: Any) -> None:
            sys.stderr.write("%s\n" % (fmt % args))

        def _token(self) -> str:
            """The token a request shows: the cookie the page keeps, or the printed URL's."""
            cookie = SimpleCookie(self.headers.get("Cookie") or "")
            if "canopy_token" in cookie:
                return cookie["canopy_token"].value
            query = urllib.parse.urlsplit(self.path).query
            return urllib.parse.parse_qs(query).get("token", [""])[0]

        def _trusted(self) -> bool:
            """Whether a request can be the page's own.

            Off loopback anyone on the network can reach the port, so only the printed URL's
            token gets in. On loopback only a loopback Host does (a rebound DNS name does not). A
            POST must be JSON from this origin, which no other web page can send without a
            preflight this server never answers.
            """
            host = self.headers.get("Host") or ""
            if self.server.token:
                if not hmac.compare_digest(self._token().encode(), self.server.token.encode()):
                    return False
            elif host.rsplit(":", 1)[0] not in LOOPBACK:
                return False
            if self.command != "POST":
                return True
            origin = self.headers.get("Origin")
            kind = (self.headers.get("Content-Type") or "").split(";")[0].strip()
            return kind == "application/json" and origin in (None, f"http://{host}")

        def do_GET(self) -> None:
            self._answer(self._get)

        def do_POST(self) -> None:
            self._answer(self._post)

        def _answer(self, route: Callable[[], None]) -> None:
            try:
                if not self._trusted():
                    return self._json(
                        HTTPStatus.FORBIDDEN, {"error": "not from this editor's printed address"}
                    )
                return route()
            except Conflict as error:
                return self._json(HTTPStatus.CONFLICT, {"error": str(error)})
            except KeyError as error:
                return self._json(HTTPStatus.BAD_REQUEST, {"error": f"missing {error}"})
            except (EditError, TypeError, ValueError) as error:
                return self._json(HTTPStatus.BAD_REQUEST, {"error": str(error)})
            except Exception as error:
                # Answered, so the page can say what went wrong instead of losing the connection.
                traceback.print_exc()
                message = f"{type(error).__name__}: {error}"
                return self._json(HTTPStatus.INTERNAL_SERVER_ERROR, {"error": message})

        def _get(self) -> None:
            url = urllib.parse.urlsplit(self.path)
            if url.path == "/" and url.query and self.server.token:
                # The printed URL: its token moves to a cookie, out of the address bar.
                self.send_response(HTTPStatus.SEE_OTHER)
                self.send_header(
                    "Set-Cookie",
                    f"canopy_token={self.server.token}; HttpOnly; SameSite=Strict; Path=/",
                )
                self.send_header("Location", "/")
                self.send_header("Content-Length", "0")
                self.end_headers()
                return None
            if url.path in STATIC:
                name, kind = STATIC[url.path]
                return self._send(HTTPStatus.OK, (HERE / "static" / name).read_bytes(), kind)
            if url.path == "/api/world":
                return self._json(HTTPStatus.OK, world.view())
            if url.path == "/api/map.png":
                return self._send(HTTPStatus.OK, world.map["image"], "image/png")
            match = re.fullmatch(r"/api/crops/O(\d+)\.jpg", url.path)
            if match:
                crop = world.directory / "crops" / f"O{match.group(1)}.jpg"
                if crop.exists():
                    return self._send(HTTPStatus.OK, crop.read_bytes(), "image/jpeg")
            return self._json(HTTPStatus.NOT_FOUND, {"error": "not found"})

        def _post(self) -> None:
            length = int(self.headers.get("Content-Length") or 0)
            body = json.loads(self.rfile.read(length) or b"{}")
            path = urllib.parse.urlsplit(self.path).path
            if path == "/api/edit":
                created = world.apply(body)
                return self._json(HTTPStatus.OK, {"created": created, "world": world.view()})
            actions = {
                "/api/undo": world.undo,
                "/api/redo": world.redo,
                "/api/save": world.save,
                "/api/reload": world.reload,
                "/api/rebase": world.rebase,
            }
            if path not in actions:
                return self._json(HTTPStatus.NOT_FOUND, {"error": "not found"})
            message = actions[path]()
            return self._json(HTTPStatus.OK, {"message": message, "world": world.view()})

        def _json(self, status: HTTPStatus, body: dict[str, Any]) -> None:
            self._send(status, json.dumps(body).encode(), "application/json")

        def _send(self, status: HTTPStatus, body: bytes, kind: str) -> None:
            self.send_response(status)
            self.send_header("Content-Type", kind)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

    return Handler


def serve(world: World, host: str = "127.0.0.1", port: int = 8765) -> ThreadingHTTPServer:
    server = ThreadingHTTPServer((host, port), handler_for(world))
    # Bound off loopback, anyone on the network can reach it: a token keeps them out.
    server.token = None if host in LOOPBACK else secrets.token_urlsafe(16)
    return server


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("world", help="a saved world directory (world.yaml, objects.bin, map)")
    parser.add_argument("--host", default="127.0.0.1", help="0.0.0.0 to edit from a tablet")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--config", default=str(CONFIG), help="canopy's config, for labels")
    args = parser.parse_args()
    try:
        world = World(args.world, args.config)
    except (OSError, ValueError, struct.error, yaml.YAMLError) as error:
        sys.exit(f"cannot edit {args.world}: {error}")
    server = serve(world, args.host, args.port)
    address = f"http://{args.host}:{server.server_address[1]}/"
    if server.token:
        # Open once from the device that edits, with 0.0.0.0 replaced by this host's address.
        address += f"?token={server.token}"
    print(f"editing {args.world} at {address}", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    if world.edits:
        print(f"{len(world.edits)} edits were not saved", file=sys.stderr)


if __name__ == "__main__":
    main()
