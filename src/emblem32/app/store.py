"""Pictures and emblems on disk: one folder each, plain files, nothing else."""

import json
import re
import secrets
import shutil
import threading
import time
from dataclasses import asdict
from io import BytesIO
from pathlib import Path
from typing import Any

from PIL import Image, ImageOps

from ..layers import Layer

LONGEST = 2400  # pictures are stored no larger than this
LARGEST_FILE = 40 * 2**20
_ID = re.compile(r"[0-9a-f]{12}")
Json = dict[str, Any]


class BadRequest(ValueError):
    """Something the person can put right; the message says how."""


def read_picture(data: bytes) -> Image.Image:
    """Any common picture file as an upright RGB image on white."""
    try:
        with Image.open(BytesIO(data)) as source:
            if source.width * source.height > 120_000_000:
                raise BadRequest("That picture is too large. Use one under 120 megapixels.")
            image = ImageOps.exif_transpose(source)
            if image.has_transparency_data:
                image = image.convert("RGBA")
                image = Image.alpha_composite(Image.new("RGBA", image.size, "white"), image)
            image = image.convert("RGB")
    except BadRequest:
        raise
    except Exception as error:
        raise BadRequest(
            "That file is not a picture this app can open. Try PNG, JPEG or WebP."
        ) from error
    if min(image.size) < 32:
        raise BadRequest("That picture is too small. Use one at least 32 pixels wide and high.")
    image.thumbnail((LONGEST, LONGEST), Image.Resampling.LANCZOS)
    return image


class Store:
    """Reads and writes emblem folders. Safe to use from several threads."""

    def __init__(self, root: Path) -> None:
        self.root = root
        self._lock = threading.RLock()
        root.mkdir(parents=True, exist_ok=True)

    def folder(self, key: str) -> Path:
        if not _ID.fullmatch(key):
            raise KeyError(key)
        path = self.root / key
        if not (path / "emblem.json").is_file():
            raise KeyError(key)
        return path

    def add(self, data: bytes, name: str) -> Json:
        image = read_picture(data)
        key = secrets.token_hex(6)
        path = self.root / key
        path.mkdir()
        image.save(path / "picture.png")
        entry: Json = {
            "id": key,
            "name": Path(name).stem[:60].strip() or "untitled",
            "added": time.time(),
            "width": image.width,
            "height": image.height,
            "versions": [],
        }
        self._write(path, entry)
        return entry

    def _write(self, path: Path, entry: Json) -> None:
        part = path / "emblem.json.part"
        part.write_text(json.dumps(entry, indent=1), encoding="utf-8")
        part.replace(path / "emblem.json")

    def get(self, key: str) -> Json:
        with self._lock:
            entry: Json = json.loads((self.folder(key) / "emblem.json").read_text(encoding="utf-8"))
        return entry

    def all(self) -> list[Json]:
        found = []
        for path in self.root.iterdir():
            try:
                found.append(self.get(path.name))
            except (KeyError, ValueError, OSError):
                continue
        return sorted(found, key=lambda e: -float(e["added"]))

    def rename(self, key: str, name: str) -> Json:
        with self._lock:
            entry = self.get(key)
            entry["name"] = name.strip()[:60] or entry["name"]
            self._write(self.folder(key), entry)
        return entry

    def remove(self, key: str) -> None:
        with self._lock:
            shutil.rmtree(self.folder(key))

    def picture(self, key: str) -> Image.Image:
        with Image.open(self.folder(key) / "picture.png") as image:
            return image.convert("RGB")

    def add_version(self, key: str, version: Json) -> Json:
        with self._lock:
            entry = self.get(key)
            version["number"] = max((v["number"] for v in entry["versions"]), default=0) + 1
            version["done"] = []
            entry["versions"].append(version)
            self._write(self.folder(key), entry)
        return version

    def version(self, key: str, number: int) -> Json:
        for v in self.get(key)["versions"]:
            if v["number"] == number:
                found: Json = v
                return found
        raise KeyError(number)

    def change_version(self, key: str, number: int, **changes: Any) -> Json:
        with self._lock:
            entry = self.get(key)
            for v in entry["versions"]:
                if v["number"] == number:
                    v.update(changes)
                    self._write(self.folder(key), entry)
                    found: Json = v
                    return found
        raise KeyError(number)

    def remove_version(self, key: str, number: int) -> None:
        with self._lock:
            entry = self.get(key)
            entry["versions"] = [v for v in entry["versions"] if v["number"] != number]
            self._write(self.folder(key), entry)


def pack(layers: list[Layer]) -> list[Json]:
    return [asdict(v) for v in layers]


def unpack(rows: list[Json]) -> list[Layer]:
    return [Layer(**{**row, "color": tuple(row["color"])}) for row in rows]
