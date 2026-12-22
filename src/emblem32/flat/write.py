"""Write a finished emblem to a folder."""

from pathlib import Path

from PIL import Image

from .build import Emblem
from .draw import render, svg
from .guide import page, text, to_json


def write_emblem(emblem: Emblem, name: str, folder: Path) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    Image.fromarray(render(emblem.layers, 1024)).save(folder / "emblem.png")
    Image.fromarray(emblem.sheet.picture()).save(folder / "sheet.png")
    for file, content in {
        "emblem.svg": svg(emblem.layers),
        "guide.html": page(emblem.layers, name),
        "guide.txt": text(emblem.layers),
        "layers.json": to_json(emblem.layers),
    }.items():
        (folder / file).write_text(content, encoding="utf-8")
