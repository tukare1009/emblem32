"""A small HTTP server for the app, from the standard library.

It listens on this computer only. `Phone` opens a second door on the home network when
asked to, behind a key, until the app is closed.
"""

import hmac
import ipaddress
import json
import os
import re
import secrets
import socket
import threading
import time
import traceback
import webbrowser
from base64 import b64encode
from collections.abc import Callable
from contextlib import suppress
from http import HTTPStatus
from http.cookies import SimpleCookie
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from importlib.resources import files
from io import BytesIO
from pathlib import Path
from typing import Any, ClassVar
from urllib.parse import parse_qs, unquote, urlsplit

import cv2
import numpy as np
from PIL import Image

from ..flat import Settings, Spot, parts
from ..flat.draw import render, svg, svg_path
from ..flat.face import BROWS, EYES, LIPS, OVAL, can_run, face_models, fetch_face_models
from ..flat.guide import page, text
from ..flat.outline import half_sizes
from ..flat.redraw import has_ground
from ..flat.sheet import Arr, Sheet
from ..flat.subject import fetch_model, model_path
from ..flat.text import fetch_reader, has_reader
from ..kinds import PALETTES
from ..layers import MAX_LAYERS
from ..shapes import SHAPES
from ..simplify import cut, window
from .jobs import Builder, Busy, Job, Part, with_steps
from .store import LARGEST_FILE, BadRequest, Json, Store, unpack

_TYPES = {
    ".html": "text/html; charset=utf-8",
    ".css": "text/css; charset=utf-8",
    ".js": "text/javascript; charset=utf-8",
    ".woff2": "font/woff2",
    ".svg": "image/svg+xml",
    ".txt": "text/plain; charset=utf-8",
}
_STATIC = files("emblem32.app") / "static"
_LOCAL = {"127.0.0.1", "localhost", "[::1]"}
# Nothing may be loaded from, or sent, anywhere else.
_POLICY = (
    "default-src 'none'; script-src 'self'; style-src 'self' 'unsafe-inline'; font-src 'self'; "
    "img-src 'self' blob: data:; connect-src 'self'; form-action 'none'; base-uri 'none'; "
    "frame-ancestors 'none'"
)
_KEY = "emblem32-key"
_REFUSED = "Not let in. Open the phone panel on the computer again and use the address it shows."


class _Server(ThreadingHTTPServer):
    daemon_threads = True
    # On Windows, reusing an address means sharing it with whoever has it already.
    allow_reuse_address = os.name != "nt"


_SHARED_BY_VPNS = ipaddress.ip_network("100.64.0.0/10")


def home_addresses() -> list[str]:
    """This computer's addresses that could be on the home network, the likeliest first.

    The default route alone would name the tunnel of a VPN. Nothing is sent to find them.
    """
    found = []
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as probe:
        try:
            probe.connect(("192.0.2.1", 9))  # a documentation address; UDP connect sends nothing
            found.append(str(probe.getsockname()[0]))
        except OSError:
            pass
    with suppress(OSError):
        found += socket.gethostbyname_ex(socket.gethostname())[2]

    def at_home(address: str) -> bool:
        ip = ipaddress.ip_address(address)
        special = ip.is_loopback or ip.is_link_local or ip in _SHARED_BY_VPNS
        return ip.is_private and not special

    # Home routers nearly always hand out 192.168; tunnels and virtual machines rarely do.
    kept = [a for a in dict.fromkeys(found) if at_home(a)]
    return sorted(kept, key=lambda a: not a.startswith("192.168."))


def _number(value: Any, low: float, high: float, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, int | float) or not low <= value <= high:
        raise BadRequest(f"{name} must be a number from {low:g} to {high:g}.")
    return float(value)


def cropped(picture: Image.Image, crop: Json) -> Image.Image:
    """The square window (left, top, side, in shares of the shorter edge) as the command line
    cuts it, so that the same picture gives the same emblem in both."""
    if not isinstance(crop, dict):
        raise BadRequest("The crop needs left, top and side.")
    short = min(picture.size)
    side = max(1, round(_number(crop.get("side", 1), 0.05, 1, "The crop size") * short))
    left = round(_number(crop.get("left", 0), -99, 99, "The crop") * short)
    top = round(_number(crop.get("top", 0), -99, 99, "The crop") * short)
    left = min(max(left, 0), picture.width - side)
    top = min(max(top, 0), picture.height - side)
    return cut(picture, left, top, side)


def read_settings(asked: Json) -> Settings:
    spots = asked.get("spots") or []
    if not isinstance(spots, list) or len(spots) > 12:
        raise BadRequest("Mark at most 12 places.")
    if not all(isinstance(s, dict) for s in spots):
        raise BadRequest("A mark needs a place.")
    box = asked.get("box")
    if box is not None and (not isinstance(box, list) or len(box) != 4):
        raise BadRequest("The subject box needs four sides.")
    try:
        return Settings(
            layers=int(_number(asked.get("layers", 32), 4, 32, "Layers")),
            colors=int(_number(asked.get("colors", 0), 0, 12, "Colors")),
            detail=_number(asked.get("detail", 0.5), 0, 1, "Detail"),
            kind=str(asked.get("kind", "auto")),
            style=str(asked.get("style", "clean")),
            palette=str(asked.get("palette", "ember")),
            mustache=None if asked.get("mustache") is None else bool(asked["mustache"]),
            mirror=None if asked.get("mirror") is None else bool(asked["mirror"]),
            letters=bool(asked.get("letters", True)),
            parts=bool(asked.get("parts", False)),
            effort=str(asked.get("effort", "full")),
            seed=int(_number(asked.get("seed", 0), 0, 10**6, "The seed")),
            box=None if box is None else tuple(_number(v, 0, 1, "The box") for v in box),  # type: ignore[arg-type]
            spots=tuple(
                Spot(
                    _number(s.get("x"), 0, 1, "A mark"),
                    _number(s.get("y"), 0, 1, "A mark"),
                    _number(s.get("radius", 0.08), 0.01, 0.5, "A mark's size"),
                )
                for s in spots
            ),
        )
    except ValueError as error:
        raise BadRequest(str(error)) from error


def _smooth(sheet: Sheet, size: int = 1024) -> Arr:
    """The draft, larger than it was worked out, with even edges instead of steps."""
    best = np.full((size, size), -1.0, np.float32)
    out = np.zeros((size, size, 3), np.uint8)
    for i, color in enumerate(sheet.palette):
        one = cv2.GaussianBlur((sheet.labels == i).astype(np.float32), (0, 0), 0.8)
        one = cv2.resize(one, (size, size), interpolation=cv2.INTER_CUBIC)
        here = one > best
        best[here], out[here] = one[here], color.astype(np.uint8)
    return out


def scan_code(text: str) -> list[str]:
    """A QR code as rows of "1" for dark and "0" for light."""
    image = cv2.QRCodeEncoder.create().encode(text)
    return ["".join("1" if v < 128 else "0" for v in row) for row in image]


class Phone:
    """The door for a phone. Shut until `open` is called."""

    def __init__(self, port: int, address: str = "") -> None:
        self.port = port
        self.given = address  # to use instead of looking for one
        self.key = ""
        self.address: str | None = None
        self._server: _Server | None = None
        self._lock = threading.Lock()

    def open(self, handler: type[BaseHTTPRequestHandler]) -> str:
        with self._lock:
            if self._server is None:
                addresses = [self.given] if self.given else home_addresses()
                if not addresses:
                    raise BadRequest("This computer is not on a network a phone could reach.")
                self.address = addresses[0]
                self.key = secrets.token_hex(6)
                try:
                    self._server = _Server((self.address, self.port), handler)
                except OSError as error:
                    raise BadRequest(
                        f"Port {self.port} on {self.address} cannot be used: {error.strerror}."
                    ) from error
                threading.Thread(target=self._server.serve_forever, daemon=True).start()
            return self.url()

    def url(self) -> str:
        return f"http://{self.address}:{self.port}/?key={self.key}" if self._server else ""

    def close(self) -> None:
        with self._lock:
            if self._server is not None:
                self._server.shutdown()
                self._server.server_close()
            self._server, self.key = None, ""


_FEATURES = (OVAL, *EYES, *BROWS, LIPS)  # outlines shown on the picture
Reply = tuple[int, str, bytes]


def _json(value: Any, status: int = 200) -> Reply:
    return status, "application/json", json.dumps(value).encode()


class App:
    """What the server can do, apart from HTTP."""

    def __init__(self, root: Path, port: int, address: str = "") -> None:
        self.store = Store(root)
        self.builder = Builder(self.store)
        self.phone = Phone(port, address)

    def state(self) -> Json:
        emblems: list[Json] = []
        for e in self.store.all():
            last = e["versions"][-1] if e["versions"] else None
            emblems.append(
                {k: e[k] for k in ("id", "name", "added")}
                | {
                    "versions": len(e["versions"]),
                    "layers": last["layers"] if last else [],
                    "done": len(last["done"]) if last else 0,
                }
            )
        return {
            "emblems": emblems,
            "finder": model_path() is not None
            and (face_models() is not None or not can_run())
            and has_reader(),
            "parts": "none" if not parts.can_run() else "here" if parts.has_files() else "away",
            "palettes": PALETTES,
            "phone": self.phone.url(),
            "building": [j.id for j in list(self.builder.jobs.values()) if not j.over],
        }

    def emblem(self, key: str) -> Json:
        entry = self.store.get(key)
        entry["versions"] = [with_steps(v, unpack(v["layers"])) for v in entry["versions"]]
        jobs = [j for j in list(self.builder.jobs.values()) if j.emblem == key and not j.over]
        entry["job"] = jobs[-1].id if jobs else None
        entry["start"] = self._start(entry)
        return entry

    @staticmethod
    def _start(entry: Json) -> Json:
        """The crop to begin with."""
        left, top, side = window(entry["width"], entry["height"])
        return {"left": left / side, "top": top / side, "side": 1}

    def build(self, key: str, asked: Json) -> Json:
        settings = read_settings(asked)
        picture = cropped(self.store.picture(key), asked.get("crop") or {})
        return {"job": self.builder.add(Job(key, picture, settings, asked)).id}

    def redraw(self, key: str, number: int, asked: Json) -> Json:
        """Draw one part of a version again, as a new version."""
        old = self.store.version(key, number)
        made = old["asked"] if isinstance(old["asked"], dict) else {}
        settings = read_settings(made)
        if settings.style == "art":
            raise BadRequest("A part of an emblem in the art style cannot be drawn again.")
        spot = Spot(
            _number(asked.get("x"), 0, 1, "The place"),
            _number(asked.get("y"), 0, 1, "The place"),
            _number(asked.get("radius"), 0.04, 0.4, "Its size"),
        )
        layers = unpack(old["layers"])
        if not has_ground(layers):
            raise BadRequest("The bottom layer must fill the whole square to redraw a part.")
        entry = self.store.get(key)
        crop = made.get("crop") or ({} if made else self._start(entry))
        picture = cropped(self.store.picture(key), crop)
        # The number the new version gets, so that no two tries are the same.
        seed = int(entry.get("last", number)) + 1
        part = Part(number, str(old["kind"]), layers, spot, seed)
        return {"job": self.builder.add(Job(key, picture, settings, old["asked"], part)).id}

    def look(self, key: str, asked: Json) -> Json:
        """The draft a build would aim for, and what was found in the picture."""
        settings = read_settings(asked)
        picture = cropped(self.store.picture(key), asked.get("crop") or {})
        try:
            seen = self.builder.look(picture, settings)
        except Busy:
            return {"busy": True}
        except ValueError as error:
            words = str(error)
            return {"wrong": f"{words[:1].upper()}{words[1:]}."}
        out = BytesIO()
        Image.fromarray(_smooth(seen.sheet)).save(out, "PNG")
        lines = [] if seen.face is None else [seen.face.points[g] for g in _FEATURES]
        return {
            "kind": seen.kind,
            "glasses": seen.glasses,
            "mustache": seen.mustache,
            "writing": seen.writing,
            "lines": [np.round(line, 3).tolist() for line in lines],
            "draft": "data:image/png;base64," + b64encode(out.getvalue()).decode(),
        }

    def change(self, key: str, number: int, asked: Json) -> Json:
        changes: Json = {}
        if "done" in asked:
            count = len(self.store.version(key, number)["layers"])
            done = asked["done"]
            if not isinstance(done, list) or not all(
                isinstance(n, int) and 1 <= n <= count for n in done
            ):
                raise BadRequest("Done must list layer numbers.")
            changes["done"] = sorted(set(done))
        version = self.store.change_version(key, number, **changes)
        return with_steps(version, unpack(version["layers"]))

    def edit(self, key: str, number: int, asked: Json) -> Json:
        """Save changed layers as a new version, so nothing is ever lost."""
        old = self.store.version(key, number)
        try:
            layers = unpack(asked["layers"])
            ok = 1 <= len(layers) <= MAX_LAYERS and all(v.shape in SHAPES for v in layers)
            for v in layers:
                ok = ok and len(v.color) == 3 and v.opacity == 1
                ok = ok and v.outline is False and isinstance(v.flip, bool)
                for c in v.color:
                    _number(c, 0, 255, "A color")
                for value in (v.cx, v.cy, v.theta):
                    _number(value, -99, 99, "A layer")
                for value in (v.sx, v.sy):
                    _number(value, 0.001, 99, "A layer's size")
        except (KeyError, TypeError) as error:
            raise BadRequest("Those layers could not be read.") from error
        if not ok:
            raise BadRequest(
                f"An emblem has 1 to {MAX_LAYERS} layers, each a known shape and color."
            )
        version = {k: old[k] for k in ("seconds", "kind", "asked")}
        if asked.get("palette") in PALETTES and isinstance(old["asked"], dict):
            version["asked"] = {**old["asked"], "palette": asked["palette"]}  # it was repainted
        version |= {"made": time.time(), "from": number, "layers": asked["layers"]}
        return with_steps(self.store.add_version(key, version), layers)

    def export(self, key: str, number: int, form: str) -> Reply:
        layers = unpack(self.store.version(key, number)["layers"])
        if form == "png":
            out = BytesIO()
            Image.fromarray(render(layers, 1024)).save(out, "PNG")
            return 200, "image/png", out.getvalue()
        if form == "svg":
            return 200, "image/svg+xml", svg(layers).encode()
        if form == "txt":
            return 200, "text/plain; charset=utf-8", text(layers).encode()
        if form == "html":
            name = self.store.get(key)["name"]
            return 200, "text/html; charset=utf-8", page(layers, name).encode()
        raise KeyError(form)


def handler_for(app: App) -> type[BaseHTTPRequestHandler]:
    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"
        server_version = "emblem32"
        timeout = 60  # so that a device that goes quiet does not hold a thread
        sys_version = ""
        routes: ClassVar[list[tuple[str, str, Callable[..., Reply]]]] = []

        def log_message(self, format: str, *args: Any) -> None:
            pass

        # Who may ask

        def _by_phone(self) -> bool:
            return bool(self.connection.getsockname()[0] != "127.0.0.1")

        def _allowed(self) -> bool:
            host = self.headers.get("Host", "").rsplit(":", 1)[0]
            if self._by_phone():
                given = parse_qs(urlsplit(self.path).query).get("key", [""])[0]
                if not given:
                    cookie = SimpleCookie(self.headers.get("Cookie", "")).get(_KEY)
                    given = cookie.value if cookie else ""
                known = hmac.compare_digest(given.encode(), app.phone.key.encode())
                return bool(app.phone.key) and known and host == app.phone.address
            # A page elsewhere could point its own name at this address.
            return host in _LOCAL

        def _same_site(self) -> bool:
            # A form or script on another site cannot set this header without permission.
            return self.headers.get("X-Emblem32") == "1"

        # Sending

        def _send(self, reply: Reply, extra: dict[str, str] | None = None) -> None:
            status, kind, body = reply
            self.send_response(status)
            self.send_header("Content-Type", kind)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Content-Security-Policy", _POLICY)
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header("Referrer-Policy", "no-referrer")
            for name, value in ({"Cache-Control": "no-store"} | (extra or {})).items():
                self.send_header(name, value)
            self.end_headers()
            if self.command != "HEAD":
                self.wfile.write(body)

        def _read(self, most: int) -> bytes:
            length = self.headers.get("Content-Length") or "0"
            if not length.isdecimal() or "Transfer-Encoding" in self.headers:
                raise BadRequest("The request does not say how long it is.")
            size = int(length)
            if not 0 <= size <= most:
                raise BadRequest(f"That file is too large. The limit is {most // 2**20} MB.")
            return self.rfile.read(size)

        def _asked(self) -> Json:
            try:
                value = json.loads(self.body or b"{}")
            except ValueError as error:
                raise BadRequest("The request could not be read.") from error
            if not isinstance(value, dict):
                raise BadRequest("The request could not be read.")
            return value

        # Answering

        def _answer(self) -> None:
            path = unquote(urlsplit(self.path).path)
            if not self._allowed():
                self.close_connection = True
                self._send(_json({"error": _REFUSED}, 403))
                return
            if self.command not in ("GET", "HEAD") and not self._same_site():
                self.close_connection = True
                self._send(_json({"error": "Refused: this did not come from the app."}, 403))
                return
            try:
                # Always read, or what is left over would pass for the next request.
                self.body = self._read(LARGEST_FILE if path == "/api/emblems" else 2**20)
                for method, pattern, action in self.routes:
                    found = re.fullmatch(pattern, path)
                    if method == ("GET" if self.command == "HEAD" else self.command) and found:
                        self._send(action(self, *found.groups()))
                        return
                self._static(path)
            except BadRequest as error:
                self.close_connection = True  # the request may not have been read to its end
                self._send(_json({"error": str(error)}, HTTPStatus.BAD_REQUEST))
            except KeyError:
                self.close_connection = True
                self._send(_json({"error": "That is no longer here."}, HTTPStatus.NOT_FOUND))
            except (ConnectionError, TimeoutError):
                self.close_connection = True
            except Exception as error:
                traceback.print_exc()
                self.close_connection = True
                self._send(_json({"error": f"The app made a mistake: {error!r}"}, 500))

        do_GET = do_HEAD = do_POST = do_PUT = do_DELETE = _answer

        def _static(self, path: str) -> None:
            name = path.lstrip("/") or "index.html"
            if self.command not in ("GET", "HEAD") or not re.fullmatch(r"[\w-]+\.\w+", name):
                raise KeyError(path)
            file = _STATIC / name
            suffix = "." + name.rsplit(".", 1)[1]
            if suffix not in _TYPES or not file.is_file():
                raise KeyError(path)
            extra = {"Cache-Control": "max-age=604800" if suffix == ".woff2" else "no-cache"}
            if name == "index.html" and self._by_phone() and "key=" in self.path:
                extra["Set-Cookie"] = f"{_KEY}={app.phone.key}; HttpOnly; SameSite=Strict; Path=/"
            self._send((200, _TYPES[suffix], file.read_bytes()), extra)

        def picture(self, key: str) -> Reply:
            return 200, "image/png", (app.store.folder(key) / "picture.png").read_bytes()

        def upload(self) -> Reply:
            name = unquote(self.headers.get("X-Name", ""))
            return _json(app.store.add(self.body, name), 201)

        def events(self, job_id: str) -> Reply:
            """Progress as server-sent events; ends the connection when the build does."""
            job = app.builder.jobs[job_id]
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Cache-Control", "no-store")
            self.send_header("Connection", "close")
            self.end_headers()
            self.close_connection = True
            for news in job.follow():
                line = ": waiting\n\n" if news is None else f"data: {json.dumps(news)}\n\n"
                self.wfile.write(line.encode())
                self.wfile.flush()
            raise ConnectionAbortedError  # all sent; there is nothing more to answer

        def stop(self, job_id: str) -> Reply:
            app.builder.jobs[job_id].stop.set()
            return _json({})

        def get_finder(self) -> Reply:
            try:
                fetch_model()
                fetch_face_models()
                fetch_reader()
            except (OSError, ValueError) as error:
                raise BadRequest(f"The subject finder could not be fetched: {error}") from error
            return _json({"finder": True})

        def get_parts(self) -> Reply:
            try:
                parts.fetch_parts()
            except (OSError, ValueError) as error:
                raise BadRequest(f"The part finder could not be fetched: {error}") from error
            return _json({"parts": "here"})

        def open_phone(self) -> Reply:
            url = app.phone.open(type(self))
            emblem = str(self._asked().get("emblem", ""))
            if emblem:
                app.store.folder(emblem)
                url += f"#/{emblem}/guide"
            return _json({"phone": url, "code": scan_code(url)})

        def close_phone(self) -> Reply:
            app.phone.close()
            return _json({"phone": ""})

        def remove(self, key: str) -> Reply:
            app.store.remove(key)
            return _json({})

        def remove_version(self, key: str, number: str) -> Reply:
            app.store.remove_version(key, int(number))
            return _json(app.emblem(key))

    shapes = {
        s: {"name": SHAPES[s].name, "path": svg_path(s), "half": [float(v) / 128 for v in half]}
        for s, half in half_sizes().items()
    }
    one, number = r"/api/emblems/(\w+)", r"/api/emblems/(\w+)/(\d+)"
    Handler.routes = [
        ("GET", "/api/state", lambda h: _json(app.state())),
        ("GET", "/api/shapes", lambda h: _json(shapes)),
        ("POST", "/api/emblems", Handler.upload),
        ("GET", one, lambda h, key: _json(app.emblem(key))),
        ("PUT", one, lambda h, key: _json(app.store.rename(key, str(h._asked().get("name", ""))))),
        ("DELETE", one, Handler.remove),
        ("GET", one + "/picture", Handler.picture),
        ("POST", one + "/look", lambda h, key: _json(app.look(key, h._asked()))),
        ("POST", one + "/build", lambda h, key: _json(app.build(key, h._asked()), 202)),
        ("PUT", number, lambda h, key, n: _json(app.change(key, int(n), h._asked()))),
        ("POST", number, lambda h, key, n: _json(app.edit(key, int(n), h._asked()), 201)),
        (
            "POST",
            number + "/redraw",
            lambda h, key, n: _json(app.redraw(key, int(n), h._asked()), 202),
        ),
        ("DELETE", number, Handler.remove_version),
        (
            "GET",
            number + r"\.(png|svg|txt|html)",
            lambda h, key, n, form: app.export(key, int(n), form),
        ),
        ("GET", r"/api/jobs/(\w+)", Handler.events),
        ("DELETE", r"/api/jobs/(\w+)", Handler.stop),
        ("POST", "/api/finder", Handler.get_finder),
        ("POST", "/api/parts", Handler.get_parts),
        ("POST", "/api/phone", Handler.open_phone),
        ("DELETE", "/api/phone", Handler.close_phone),
    ]
    return Handler


def serve(
    root: Path | None = None,
    port: int = 8732,
    *,
    address: str = "",
    open_browser: bool = True,
    ready: Callable[[str], None] = print,
) -> None:
    """Run the app until it is interrupted. `address` is where a phone would reach it."""
    app = App(root or Path.home() / ".emblem32", port, address)
    server = _Server(("127.0.0.1", port), handler_for(app))
    app.phone.port = server.server_address[1]
    url = f"http://127.0.0.1:{server.server_address[1]}/"
    ready(f"emblem32 is at {url}  (Ctrl+C to stop)")
    if open_browser:
        webbrowser.open(url)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        app.phone.close()
        server.server_close()
