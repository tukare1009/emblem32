"""The app: its folder of emblems, its builds, and who it answers."""

import json
import threading
from base64 import b64decode
from collections.abc import Iterator
from dataclasses import dataclass
from http.client import HTTPConnection
from http.server import ThreadingHTTPServer
from io import BytesIO
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pytest
from PIL import Image

from emblem32 import app as package
from emblem32 import cli
from emblem32.app import jobs, server
from emblem32.app.store import BadRequest, Store, read_picture
from emblem32.flat import Settings, parts
from emblem32.kinds import KINDS
from emblem32.simplify import square, within_reason

MINE = {"X-Emblem32": "1"}


def png(image: Image.Image) -> bytes:
    out = BytesIO()
    image.save(out, "PNG")
    return out.getvalue()


@dataclass
class Client:
    port: int
    app: server.App
    host: str = "127.0.0.1"

    def ask(
        self,
        method: str,
        path: str,
        body: Any = None,
        headers: dict[str, str] | None = None,
    ) -> tuple[int, dict[str, str], bytes]:
        line = HTTPConnection(self.host, self.port, timeout=60)
        data = body if isinstance(body, bytes) or body is None else json.dumps(body).encode()
        line.request(method, path, data, MINE if headers is None else headers)
        reply = line.getresponse()
        out = reply.status, dict(reply.getheaders()), reply.read()
        line.close()
        return out

    def json(self, method: str, path: str, body: Any = None, want: int = 200) -> Any:
        status, _, data = self.ask(method, path, body)
        assert status == want, data
        return json.loads(data)

    def built(self, picture: bytes) -> str:
        """The id of an emblem with one small finished version."""
        key = str(self.json("POST", "/api/emblems", picture, 201)["id"])
        asked = {"effort": "quick", "layers": 6}
        job = self.json("POST", f"/api/emblems/{key}/build", asked, 202)["job"]
        _, _, news = self.ask("GET", f"/api/jobs/{job}")
        last = json.loads(news.decode().strip().rsplit("data: ", 1)[1])
        assert last["state"] == "finished", last
        return key


@pytest.fixture(autouse=True)
def alone(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setenv("EMBLEM32_CACHE", str(tmp_path / "cache"))
    monkeypatch.setattr(jobs, "warm_up", lambda: None)


@pytest.fixture
def client(tmp_path: Path) -> Iterator[Client]:
    app = server.App(tmp_path / "emblems", 0)
    web = ThreadingHTTPServer(("127.0.0.1", 0), server.handler_for(app))
    web.daemon_threads = True
    threading.Thread(target=web.serve_forever, daemon=True).start()
    yield Client(web.server_address[1], app)
    app.phone.close()
    web.shutdown()
    web.server_close()


# Pictures and folders


def test_pictures_come_in_upright_on_white_and_not_too_large(scene: Image.Image) -> None:
    clear = Image.new("RGBA", (100, 80), (0, 0, 0, 0))
    assert read_picture(png(clear)).getpixel((5, 5)) == (255, 255, 255)
    assert max(read_picture(png(scene.resize((3000, 1500)))).size) == 2400
    for bad in (b"not a picture", png(Image.new("RGB", (10, 10)))):
        with pytest.raises(BadRequest):
            read_picture(bad)


def test_names_that_are_not_ours_never_reach_the_disk(tmp_path: Path) -> None:
    store = Store(tmp_path / "in")
    (tmp_path / "emblem.json").write_text("{}", encoding="utf-8")
    for key in ("..", "../..", "0123456789ab", ""):
        with pytest.raises(KeyError):
            store.folder(key)


def test_a_damaged_folder_does_not_hide_the_others(tmp_path: Path, scene: Image.Image) -> None:
    store = Store(tmp_path)
    good = store.add(png(scene), "good.png")
    broken = tmp_path / "ffffffffffff"
    broken.mkdir()
    (broken / "emblem.json").write_text("{", encoding="utf-8")
    assert [e["name"] for e in store.all()] == ["good"]
    assert store.rename(good["id"], "  ")["name"] == "good"


# From picture to guide


def test_a_picture_becomes_an_emblem_with_a_guide(client: Client, scene: Image.Image) -> None:
    key = client.built(png(scene))
    entry = client.json("GET", f"/api/emblems/{key}")
    version = entry["versions"][0]
    assert 2 <= len(version["layers"]) <= 6
    assert len(version["steps"]) == len(version["layers"])
    assert entry["job"] is None

    done = client.json("PUT", f"/api/emblems/{key}/1", {"done": [2, 1, 1]})
    assert done["done"] == [1, 2]
    state = client.json("GET", "/api/state")
    assert state["emblems"][0]["done"] == 2

    for form, kind in {
        "png": "image/png",
        "svg": "image/svg+xml",
        "txt": "text/plain",
        "html": "text/html",
    }.items():
        status, headers, data = client.ask("GET", f"/api/emblems/{key}/1.{form}")
        assert status == 200 and headers["Content-Type"].startswith(kind) and data


def test_a_change_is_kept_beside_the_original(client: Client, scene: Image.Image) -> None:
    key = client.built(png(scene))
    layers = client.json("GET", f"/api/emblems/{key}")["versions"][0]["layers"]
    changed = client.json("POST", f"/api/emblems/{key}/1", {"layers": layers[:-1]}, 201)
    assert changed["number"] == 2 and changed["from"] == 1
    assert "palette" not in changed["asked"]
    repainted = {"layers": layers[:-1], "palette": "harbor"}
    third = client.json("POST", f"/api/emblems/{key}/1", repainted, 201)
    assert third["asked"]["palette"] == "harbor"
    client.json("DELETE", f"/api/emblems/{key}/3")

    strange = [
        [],
        [{**layers[0], "shape": "nothing"}],
        [{**layers[0], "color": [1, 2]}],
        [{**layers[0], "color": [1, 2, "3"]}],
        [{**layers[0], "cx": '"/><script>'}],
        [{**layers[0], "opacity": 0.5}],
        [{**layers[0], "sx": 0}],
        [{**layers[0], "flip": 1}],
        [{"shape": "square-full"}],
        layers * 20,
    ]
    for wrong in strange:
        client.json("POST", f"/api/emblems/{key}/1", {"layers": wrong}, 400)
    assert len(client.json("GET", f"/api/emblems/{key}")["versions"]) == 2

    left = client.json("DELETE", f"/api/emblems/{key}/1")
    assert [v["number"] for v in left["versions"]] == [2]
    assert client.json("PUT", f"/api/emblems/{key}", {"name": "mine"})["name"] == "mine"
    client.json("DELETE", f"/api/emblems/{key}")
    client.json("GET", f"/api/emblems/{key}", want=404)


def test_another_version_remembers_its_seed(client: Client, scene: Image.Image) -> None:
    key = client.built(png(scene))
    asked = {"effort": "quick", "layers": 6, "seed": 1}
    job = client.json("POST", f"/api/emblems/{key}/build", asked, 202)["job"]
    client.ask("GET", f"/api/jobs/{job}")
    first, second = client.json("GET", f"/api/emblems/{key}")["versions"]
    assert "seed" not in first["asked"]
    assert second["asked"]["seed"] == 1
    assert second["layers"] != first["layers"]


def test_a_draft_shows_what_a_build_would_aim_for(
    client: Client, scene: Image.Image, monkeypatch: pytest.MonkeyPatch
) -> None:
    key = client.json("POST", "/api/emblems", png(scene), 201)["id"]
    seen = client.json("POST", f"/api/emblems/{key}/look", {})
    assert seen["kind"] in KINDS and seen["lines"] == []
    kind, data = seen["draft"].split(",")
    assert kind == "data:image/png;base64"
    assert Image.open(BytesIO(b64decode(data))).size == (1024, 1024)

    # What cannot be drawn is said, not raised: the settings are still being chosen.
    wrong = client.json("POST", f"/api/emblems/{key}/look", {"style": "art"})
    assert "face" in wrong["wrong"] and "draft" not in wrong

    begun, go = threading.Event(), threading.Event()

    def slow(*_: object) -> None:
        begun.set()
        go.wait(20)
        raise ValueError("enough")

    monkeypatch.setattr(jobs, "draw_emblem", slow)
    job = client.json("POST", f"/api/emblems/{key}/build", {}, 202)["job"]
    assert begun.wait(20)
    assert client.json("POST", f"/api/emblems/{key}/look", {}) == {"busy": True}
    go.set()
    assert b'"Enough."' in client.ask("GET", f"/api/jobs/{job}")[2]


def test_a_draft_nobody_waits_for_is_not_drawn(
    tmp_path: Path, scene: Image.Image, monkeypatch: pytest.MonkeyPatch
) -> None:
    begun, go, drawn = threading.Event(), threading.Event(), []

    def slow(picture: Image.Image, settings: Settings) -> None:
        drawn.append(settings.layers)
        begun.set()
        go.wait(20)

    monkeypatch.setattr(jobs, "warm_up", lambda: None)
    monkeypatch.setattr(jobs, "look_at", slow)
    builder = jobs.Builder(Store(tmp_path))
    first = threading.Thread(target=builder.look, args=(scene, Settings(layers=8)))
    first.start()
    assert begun.wait(20)
    with pytest.raises(jobs.Busy):
        builder.look(scene, Settings(layers=9), patience=0.01)
    go.set()
    first.join(20)
    builder.look(scene, Settings(layers=10))
    assert drawn == [8, 10]


def test_a_build_can_be_stopped(
    client: Client, scene: Image.Image, monkeypatch: pytest.MonkeyPatch
) -> None:
    begun, go = threading.Event(), threading.Event()

    def slow(picture: object, settings: object, on_step: Any) -> None:
        on_step(0.1, [])
        begun.set()
        go.wait(20)
        on_step(0.2, [])

    monkeypatch.setattr(jobs, "draw_emblem", slow)
    key = client.json("POST", "/api/emblems", png(scene), 201)["id"]
    first = client.json("POST", f"/api/emblems/{key}/build", {}, 202)["job"]
    second = client.json("POST", f"/api/emblems/{key}/build", {}, 202)["job"]
    assert begun.wait(20)
    assert set(client.json("GET", "/api/state")["building"]) == {first, second}
    for job in (first, second):
        client.json("DELETE", f"/api/jobs/{job}")
    go.set()
    for job in (first, second):
        assert b'"stopped"' in client.ask("GET", f"/api/jobs/{job}")[2]
    assert client.json("GET", f"/api/emblems/{key}")["versions"] == []


def test_a_build_that_fails_says_why(
    client: Client, scene: Image.Image, monkeypatch: pytest.MonkeyPatch
) -> None:
    def broken(*args: object) -> None:
        raise RuntimeError("out of paint")

    monkeypatch.setattr(jobs, "draw_emblem", broken)
    key = client.json("POST", "/api/emblems", png(scene), 201)["id"]
    job = client.json("POST", f"/api/emblems/{key}/build", {}, 202)["job"]
    assert b"out of paint" in client.ask("GET", f"/api/jobs/{job}")[2]

    def unfit(*args: object) -> None:
        raise ValueError("no face was found")

    monkeypatch.setattr(jobs, "draw_emblem", unfit)
    job = client.json("POST", f"/api/emblems/{key}/build", {}, 202)["job"]
    assert b'"No face was found."' in client.ask("GET", f"/api/jobs/{job}")[2]


def test_requests_that_make_no_sense_are_explained(client: Client, scene: Image.Image) -> None:
    key = client.json("POST", "/api/emblems", png(scene), 201)["id"]
    senseless: tuple[Any, ...] = (
        {"layers": 99},
        {"layers": "many"},
        {"kind": "statue"},
        {"spots": [{"x": 2, "y": 0}]},
        {"spots": [{}] * 13},
        {"box": [0, 1]},
        {"crop": {"side": 7}},
        {"crop": {"left": "a"}},
        {"crop": [1]},
        {"spots": [1]},
        {"kind": "scene", "box": [0.1, 0.1, 0.9, 0.9]},
        {"box": [0.1, 0.1, 0.12, 0.12]},
        [1],
    )
    for asked in senseless:
        assert client.json("POST", f"/api/emblems/{key}/build", asked, 400)["error"]
    assert client.json("POST", f"/api/emblems/{key}/build", b"{", 400)["error"]
    client.json("POST", "/api/emblems", b"no picture", 400)
    client.json("GET", "/api/nothing", want=404)
    client.json("GET", "/../__init__.py", want=404)
    client.json("GET", "/../static/OFL.txt", want=404)  # a file that is there, by another way
    assert client.ask("GET", "/OFL.txt")[0] == 200
    client.json("PUT", f"/api/emblems/{key}/1", {"done": []}, 404)
    huge = client.ask("POST", "/api/emblems", None, {**MINE, "Content-Length": str(2**30)})
    assert huge[0] == 400
    for headers in ({"Content-Length": "x"}, {"Transfer-Encoding": "chunked"}):
        assert client.ask("POST", "/api/phone", None, MINE | headers)[0] == 400


def test_the_crop_is_a_square_window() -> None:
    picture = Image.new("RGB", (400, 200), "red")
    picture.paste("blue", (200, 0, 400, 200))
    right = server.cropped(picture, {"left": 1, "top": 0, "side": 1})
    assert right.size == (512, 512)
    assert right.getpixel((400, 400)) == (0, 0, 255)


@pytest.mark.parametrize("size", [(700, 700), (800, 600), (801, 600), (600, 1000), (2600, 1701)])
def test_a_picture_is_cut_as_on_the_command_line(size: tuple[int, int], tmp_path: Path) -> None:
    noise = np.random.default_rng(3).integers(0, 256, (size[1], size[0], 3), np.uint8)
    buffer = BytesIO()
    Image.fromarray(noise).save(buffer, "PNG")
    app = server.App(tmp_path, 0)
    key = app.store.add(buffer.getvalue(), "noise.png")["id"]
    start = json.loads(json.dumps(app.emblem(key)["start"]))  # as the page gets and returns it
    here = server.cropped(app.store.picture(key), start)
    there = square(within_reason(Image.fromarray(noise)))
    assert here.tobytes() == there.tobytes()


# Who may ask


def test_only_this_app_on_this_computer_is_answered(client: Client) -> None:
    assert client.ask("GET", "/api/state", headers={"Host": "evil.example"})[0] == 403
    assert client.ask("DELETE", "/api/phone", headers={})[0] == 403
    status, headers, body = client.ask("GET", "/")
    assert status == 200 and b"<script" in body
    policy = headers["Content-Security-Policy"]
    assert "default-src 'none'" in policy and "http" not in policy
    assert client.ask("HEAD", "/app.js")[2] == b""


def test_the_page_asks_nothing_of_other_computers() -> None:
    static = Path(package.__file__).parent / "static"
    for file in static.iterdir():
        if file.suffix in {".html", ".js", ".css"}:
            written = file.read_text(encoding="utf-8").replace("http://www.w3.org/2000/svg", "")
            assert "http:" not in written and "https:" not in written, file.name


def test_a_phone_is_let_in_with_the_key_only(
    client: Client, monkeypatch: pytest.MonkeyPatch, scene: Image.Image
) -> None:
    # Another loopback address stands in for the home network.
    monkeypatch.setattr(server, "home_addresses", lambda: ["127.0.0.2"])
    key = client.json("POST", "/api/emblems", png(scene), 201)["id"]
    try:
        opened = client.json("POST", "/api/phone", {"emblem": key})
    except AssertionError:
        pytest.skip("this system has one loopback address")
    door = client.app.phone._server
    assert door is not None
    phone = Client(door.server_address[1], client.app, "127.0.0.2")
    secret = client.app.phone.key
    assert f"?key={secret}" in opened["phone"] and opened["phone"].endswith(f"#/{key}/guide")

    code = np.array([[int(v) for v in row] for row in opened["code"]], np.uint8)
    paper = np.pad(255 - code * 255, 4, constant_values=255)
    found = {
        cv2.QRCodeDetector().detectAndDecode(np.kron(paper, np.ones((k, k), np.uint8)))[0]
        for k in (3, 4, 5, 6, 7)  # OpenCV's reader misses some sizes
    }
    assert opened["phone"] in found

    assert phone.ask("GET", "/api/state")[0] == 403
    assert phone.ask("GET", "/?key=wrong")[0] == 403
    status, headers, _ = phone.ask("GET", f"/?key={secret}")
    assert status == 200 and "HttpOnly" in headers["Set-Cookie"]
    cookie = headers["Set-Cookie"].split(";")[0]
    assert phone.ask("GET", "/api/state", headers={"Cookie": cookie})[0] == 200

    assert client.json("DELETE", "/api/phone") == {"phone": ""}
    with pytest.raises(OSError):
        phone.ask("GET", "/api/state", headers={"Cookie": cookie})


def test_without_a_network_the_phone_door_stays_shut(
    client: Client, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(server, "home_addresses", lambda: [])
    assert "network" in client.json("POST", "/api/phone", {}, 400)["error"]


def test_a_style_is_read_and_checked(client: Client) -> None:
    art = server.read_settings({"style": "art", "palette": "moss", "mustache": True})
    assert (art.style, art.palette, art.mustache) == ("art", "moss", True)
    assert server.read_settings({}).style == "clean"
    toon = server.read_settings({"style": "cartoon", "kind": "face", "mustache": True, "detail": 1})
    assert (toon.style, toon.kind) == ("cartoon", "face")
    for wrong in ({"style": "oil"}, {"palette": "mud"}, {"style": "art", "kind": "scene"}):
        with pytest.raises(BadRequest):
            server.read_settings(wrong)
    assert "ember" in client.json("GET", "/api/state")["palettes"]


def test_the_subject_finder_is_fetched_only_when_asked(
    client: Client, monkeypatch: pytest.MonkeyPatch
) -> None:
    assert client.json("GET", "/api/state")["finder"] is False
    got: list[str] = []
    monkeypatch.setattr(server, "fetch_model", lambda: got.append("subject"))
    monkeypatch.setattr(server, "fetch_face_models", lambda: got.append("face"))
    monkeypatch.setattr(server, "fetch_reader", lambda: got.append("text"))
    assert client.json("POST", "/api/finder")["finder"] is True

    assert got == ["subject", "face", "text"]

    def offline() -> None:
        raise OSError("no network")

    monkeypatch.setattr(server, "fetch_model", offline)
    assert "no network" in client.json("POST", "/api/finder", want=400)["error"]


def test_the_part_finder_is_offered_and_fetched_only_when_asked(
    client: Client, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(parts, "can_run", lambda: False)
    assert client.json("GET", "/api/state")["parts"] == "none"
    monkeypatch.setattr(parts, "can_run", lambda: True)
    monkeypatch.setattr(parts, "has_files", lambda: False)
    assert client.json("GET", "/api/state")["parts"] == "away"
    got: list[str] = []
    monkeypatch.setattr(parts, "fetch_parts", lambda: got.append("parts"))
    assert client.json("POST", "/api/parts")["parts"] == "here"
    assert got == ["parts"]

    def offline() -> None:
        raise OSError("no network")

    monkeypatch.setattr(parts, "fetch_parts", offline)
    assert "no network" in client.json("POST", "/api/parts", want=400)["error"]
    assert server.read_settings({"parts": True}).parts
    assert not server.read_settings({}).parts


# Starting it


def test_one_connection_carries_many_requests(
    client: Client, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A body that a route does not use must not pass for the next request."""
    monkeypatch.setattr(server, "fetch_model", lambda: None)
    line = HTTPConnection("127.0.0.1", client.port, timeout=30)
    for method, path in (("POST", "/api/finder"), ("GET", "/api/state"), ("DELETE", "/api/phone")):
        line.request(method, path, b"{}", MINE)
        reply = line.getresponse()
        assert reply.status == 200, (method, path)
        reply.read()
    line.close()


def test_a_mistake_in_the_app_is_answered(
    client: Client, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    def broken() -> None:
        raise ZeroDivisionError

    monkeypatch.setattr(client.app, "state", broken)
    assert "mistake" in client.json("GET", "/api/state", want=500)["error"]
    assert "ZeroDivisionError" in capsys.readouterr().err


def test_a_failing_warm_up_does_not_stop_later_builds(
    tmp_path: Path, scene: Image.Image, monkeypatch: pytest.MonkeyPatch
) -> None:
    def broken() -> None:
        raise RuntimeError

    monkeypatch.setattr(jobs, "warm_up", broken)
    store = Store(tmp_path / "other")
    key = store.add(png(scene), "a")["id"]
    settings = server.read_settings({"effort": "quick", "layers": 4})
    job = jobs.Builder(store).add(jobs.Job(key, scene.resize((64, 64)), settings, {}))
    assert [n for n in job.follow() if n][-1]["state"] == "finished"


def test_the_home_network_is_told_from_a_tunnel(monkeypatch: pytest.MonkeyPatch) -> None:
    every = ["127.0.0.1", "100.90.1.2", "169.254.3.4", "8.8.8.8", "10.5.0.2", "192.168.1.20"]
    monkeypatch.setattr("socket.gethostbyname_ex", lambda name: (name, [], every))
    found = server.home_addresses()
    assert found[0].startswith("192.168.") and "192.168.1.20" in found
    assert not {"127.0.0.1", "100.90.1.2", "169.254.3.4", "8.8.8.8"} & set(found)


def test_a_number_is_not_used_twice(tmp_path: Path, scene: Image.Image) -> None:
    store = Store(tmp_path)
    key = store.add(png(scene), "a")["id"]
    assert [store.add_version(key, {"layers": []})["number"] for _ in range(2)] == [1, 2]
    store.remove_version(key, 2)
    assert store.add_version(key, {"layers": []})["number"] == 3


def test_the_app_starts_from_the_command_line(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    def interrupted(self: ThreadingHTTPServer) -> None:
        raise KeyboardInterrupt

    opened: list[str] = []
    monkeypatch.setattr(ThreadingHTTPServer, "serve_forever", interrupted)
    monkeypatch.setattr("webbrowser.open", opened.append)
    assert cli.main(["app", "--folder", str(tmp_path / "emblems"), "--port", "0"]) == 0
    assert opened and opened[0].startswith("http://127.0.0.1:")
    assert opened[0] in capsys.readouterr().out


def test_a_taken_port_is_explained(
    client: Client, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    asked = ["app", "--folder", str(tmp_path), "--port", str(client.port), "--no-browser"]
    assert cli.main(asked) == 1
    assert "--port" in capsys.readouterr().err


def test_a_part_is_drawn_again_as_a_new_version(client: Client, scene: Image.Image) -> None:
    key = client.built(png(scene))
    here = {"x": 0.5, "y": 0.5, "radius": 0.2}
    job = client.json("POST", f"/api/emblems/{key}/1/redraw", here, 202)["job"]
    assert b'"finished"' in client.ask("GET", f"/api/jobs/{job}")[2]
    first, second = client.json("GET", f"/api/emblems/{key}")["versions"]
    assert (second["from"], second["part"], second["asked"]) == (1, here, first["asked"])
    assert second["kind"] == first["kind"]
    assert 1 <= len(second["layers"]) <= 6
    assert len(second["steps"]) == len(second["layers"])


def test_a_part_to_draw_again_is_checked(client: Client, scene: Image.Image) -> None:
    key = client.built(png(scene))
    path = f"/api/emblems/{key}/1/redraw"
    for wrong in ({}, {"x": 2, "y": 0.5, "radius": 0.2}, {"x": 0.5, "y": 0.5, "radius": 0.9}):
        assert "error" in client.json("POST", path, wrong, 400)
    here = {"x": 0.5, "y": 0.5, "radius": 0.2}
    client.json("POST", f"/api/emblems/{key}/7/redraw", here, 404)
    client.app.store.change_version(key, 1, asked={"style": "art"})
    assert "art style" in client.json("POST", path, here, 400)["error"]


def test_a_waiting_part_shows_the_emblem_and_can_be_stopped(
    client: Client, scene: Image.Image, monkeypatch: pytest.MonkeyPatch
) -> None:
    key = client.built(png(scene))
    begun, go = threading.Event(), threading.Event()
    seen: list[str] = []

    def slow(picture: object, settings: Settings) -> None:
        seen.append(settings.kind)
        begun.set()
        go.wait(20)
        raise ValueError("the picture could not be read")

    monkeypatch.setattr(jobs, "look_at", slow)
    here = {"x": 0.5, "y": 0.5, "radius": 0.2}
    path = f"/api/emblems/{key}/1/redraw"
    first, second = (client.json("POST", path, here, 202)["job"] for _ in range(2))
    assert begun.wait(20)
    version = client.json("GET", f"/api/emblems/{key}")["versions"][0]
    waiting = json.loads(json.dumps(client.app.builder.jobs[second].news["layers"]))
    assert waiting == version["layers"]
    client.json("DELETE", f"/api/jobs/{second}")
    go.set()
    assert b"could not be read" in client.ask("GET", f"/api/jobs/{first}")[2]
    assert b'"stopped"' in client.ask("GET", f"/api/jobs/{second}")[2]
    assert seen == [version["kind"]]
    assert len(client.json("GET", f"/api/emblems/{key}")["versions"]) == 1


def test_a_part_needs_a_ground_beneath_it(client: Client, scene: Image.Image) -> None:
    key = client.built(png(scene))
    layers = client.json("GET", f"/api/emblems/{key}")["versions"][0]["layers"]
    client.json("POST", f"/api/emblems/{key}/1", {"layers": layers[1:]}, 201)
    here = {"x": 0.5, "y": 0.5, "radius": 0.2}
    assert "bottom" in client.json("POST", f"/api/emblems/{key}/2/redraw", here, 400)["error"]
