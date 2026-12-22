"""Image in, emblem out: flatten, build one or more attempts, keep the best, export."""

import math
import re
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
from PIL import Image

from . import cpu_search
from .arrays import Array, to_array, to_image
from .export import write_build
from .focus import MAX_WEIGHT, FeatureSpot, attention_map, face_spots, zoom_to_face
from .layers import Layer, SearchConfig, render_layers
from .simplify import is_flat, load_image, normalize, redraw_as_polygons, reduce_palette, square

if TYPE_CHECKING:
    from .judge import Models
    from .torch_search import TorchConfig

Log = Callable[[str], None]

POLYGON_COLORS = 14
PALETTE_COLORS = 16
MAX_SEED = 2**32 - 1
ATTEMPT_NAME = re.compile(r"attempt_\d+_seed\d+(_structure|_greedy)?\.png")


@dataclass
class Options:
    """What to build and how. The defaults run the CPU engine once."""

    engine: str = "cpu"  # or "torch"
    device: str = "auto"  # torch engine: auto, cuda or cpu
    seed: int = 0
    best_of: int = 1
    builder: str = "auto"  # torch engine: structure, greedy, or auto to alternate
    # Flatten to this many colors first; 0 matches the raw image. None picks
    # POLYGON_COLORS or PALETTE_COLORS, depending on how the image is flattened.
    colors: int | None = None
    simplify: str = "auto"  # polygons, palette, or auto to choose by image
    simplify_candidates: int = 4  # with models: redraw this often and keep the best
    edge_weight: float = 3.5
    spots: list[FeatureSpot] = field(default_factory=list)
    find_faces: bool = True
    models: bool = True  # torch engine: use DINOv2, CLIP and SAM if transformers is installed
    clip_weight: float = 3.0
    sam: bool = True
    search: SearchConfig = field(default_factory=SearchConfig)
    torch: "TorchConfig | None" = None

    def __post_init__(self) -> None:
        for name, allowed in (
            ("engine", ("cpu", "torch")),
            ("device", ("auto", "cuda", "cpu")),
            ("builder", ("auto", "structure", "greedy")),
            ("simplify", ("auto", "polygons", "palette")),
        ):
            if getattr(self, name) not in allowed:
                raise ValueError(f"{name} must be one of {', '.join(allowed)}")
        if self.best_of < 1:
            raise ValueError("best_of must be at least 1")
        if not 0 <= self.seed <= MAX_SEED:
            raise ValueError(f"seed must be between 0 and {MAX_SEED}")
        # Written so that NaN, which fails every comparison, is refused too.
        if not 0.0 <= self.edge_weight <= MAX_WEIGHT:
            raise ValueError(f"edge_weight must be between 0 and {MAX_WEIGHT:g}")
        if self.colors not in (None, 0) and not 2 <= self.colors <= 256:
            raise ValueError("colors must be 0, or between 2 and 256")


@dataclass
class Result:
    layers: list[Layer]
    rmse: float  # against the flattened target, at the working resolution
    seed: int
    builder: str
    reference: Image.Image
    target: Image.Image


@dataclass
class _Attempt:
    layers: list[Layer]
    canvas: Array
    target: Array
    flattened: Image.Image
    seed: int
    builder: str
    scores: tuple[float, ...] = ()  # one per judge, lower is better
    blend: float = 0.0


def choose_attempt(scores: Sequence[tuple[float, ...]], blends: Sequence[float]) -> int:
    """The attempt with the best total rank across judges; the blend breaks ties.

    Ranks are used because a weighted sum lets the judge with the widest spread decide.
    """
    totals = [0] * len(scores)
    for judge in range(len(scores[0])):
        for rank, i in enumerate(sorted(range(len(scores)), key=lambda i: scores[i][judge])):
            totals[i] += rank
    return min(range(len(scores)), key=lambda i: (totals[i], blends[i]))


def pixel_score(canvas: Array, target: Array, weight: Array) -> float:
    """Weighted squared error plus how badly the edges line up."""
    error = float((weight * (canvas - target) ** 2).mean())
    cy, cx = np.gradient(canvas.mean(-1))
    ty, tx = np.gradient(target.mean(-1))
    return error + 2.0 * float(((np.hypot(cx, cy) - np.hypot(tx, ty)) ** 2).mean())


def _flatten(
    reference: Image.Image, options: Options, seed: int, models: "Models | None", log: Log
) -> Image.Image:
    if options.colors == 0:
        return reference
    mode = options.simplify
    if mode == "auto":
        mode = "palette" if is_flat(reference) else "polygons"
    if mode == "palette":
        return reduce_palette(reference, options.colors or PALETTE_COLORS)
    colors = options.colors or POLYGON_COLORS
    count = max(options.simplify_candidates, 1) if models else 1
    saliency = models.saliency if models else None
    candidates = [
        redraw_as_polygons(reference, colors, seed * 997 + i, saliency) for i in range(count)
    ]
    if models is None or count == 1:
        return candidates[0]
    distances = [models.blend(models.scores(to_array(c))) for c in candidates]
    log("  redraws scored " + ", ".join(f"{d:.4f}" for d in distances))
    return candidates[distances.index(min(distances))]


def build(
    image: str | Path | Image.Image,
    options: Options | None = None,
    outdir: str | Path | None = None,
    log: Log = lambda message: None,
) -> Result:
    """Build an emblem for an image and, if `outdir` is given, write its files there."""
    options = options or Options()
    reference = square(normalize(image) if isinstance(image, Image.Image) else load_image(image))
    out = Path(outdir) if outdir is not None else None
    if out is not None:
        out.mkdir(parents=True, exist_ok=True)
    res = options.search.res

    if options.find_faces:
        reference, zoom = zoom_to_face(reference)
        if zoom > 1.0:
            log(f"zoomed {zoom:.2f}x to the face")
    spots = options.spots
    if options.find_faces and not spots:
        spots = face_spots(reference)
        if spots:
            log("face found; extra attention on the eyes and mouth")

    models = None
    engine: Callable[[Array, SearchConfig, Array], tuple[list[Layer], Array]]
    if options.engine == "torch":
        models, engine = _torch_engine(reference, options, spots, log)
    else:

        def engine(target: Array, config: SearchConfig, weight: Array) -> tuple[list[Layer], Array]:
            return cpu_search.search(target, config, weight, _reporter(target, log))

    attempts: list[_Attempt] = []
    flattened = reference
    for number in range(options.best_of):
        seed = options.seed + number
        builder = options.builder
        if options.engine == "cpu":
            builder = "greedy"  # the only one it has
        elif builder == "auto":
            builder = "structure" if number % 2 == 0 else "greedy"
        config = replace(options.search, seed=seed, builder=builder)
        label = f"seed {seed}"
        if options.engine == "torch":
            label += f", {builder} builder"
        log(f"attempt {number + 1} of {options.best_of} ({label})")
        flattened = _flatten(reference, options, seed, models, log)
        target = to_array(flattened.resize((res, res), Image.Resampling.LANCZOS))
        weight = attention_map(target, options.edge_weight, spots)
        layers, canvas = engine(target, config, weight)
        attempt = _Attempt(layers, canvas, target, flattened, seed, builder)
        if models:
            attempt.scores = models.scores(canvas)
            attempt.blend = models.blend(attempt.scores)
        else:
            attempt.blend = pixel_score(canvas, target, weight)
            attempt.scores = (attempt.blend,)
        attempts.append(attempt)
        if number == 0 and out is not None:
            _clear_attempts(out)
        if options.best_of > 1:
            log("  scores (lower is better): " + ", ".join(f"{s:.4f}" for s in attempt.scores))
            if out is not None:
                (out / "attempts").mkdir(exist_ok=True)
                name = f"attempt_{number + 1}_seed{seed}"
                name += f"_{builder}.png" if options.engine == "torch" else ".png"
                to_image(render_layers(layers, 512)).save(out / "attempts" / name)

    winner = attempts[choose_attempt([a.scores for a in attempts], [a.blend for a in attempts])]
    if options.best_of > 1:
        log(f"kept the attempt with seed {winner.seed}")
    if out is not None:
        winner.flattened.save(out / "simplified.png")
        write_build(winner.layers, [reference, winner.flattened], out)
    return Result(
        layers=winner.layers,
        rmse=_rmse(winner.canvas, winner.target),
        seed=winner.seed,
        builder=winner.builder,
        reference=reference,
        target=winner.flattened,
    )


def _clear_attempts(outdir: Path) -> None:
    """Remove an earlier build's attempts, and their folder if nothing else is in it."""
    folder = outdir / "attempts"
    if not folder.is_dir():
        return
    for path in list(folder.iterdir()):
        if ATTEMPT_NAME.fullmatch(path.name):
            path.unlink()
    if not any(folder.iterdir()):
        folder.rmdir()


def _rmse(canvas: Array, target: Array) -> float:
    return math.sqrt(float(((canvas - target) ** 2).mean()))


def _reporter(target: Array, log: Log) -> cpu_search.Progress:
    start = time.perf_counter()

    def report(done: int, total: int, canvas: Array) -> None:
        elapsed = time.perf_counter() - start
        log(f"  layer {done:>2}/{total}  rmse {_rmse(canvas, target):6.2f}  {elapsed:6.1f}s")

    return report


def _torch_engine(
    reference: Image.Image, options: Options, spots: list[FeatureSpot], log: Log
) -> "tuple[Models | None, Callable[[Array, SearchConfig, Array], tuple[list[Layer], Array]]]":
    try:
        import torch

        from . import torch_search
    except ImportError as error:
        raise RuntimeError(
            f"the torch engine needs the 'torch' extra ({error.name} is missing)"
        ) from error

    name = options.device
    if name == "auto":
        name = "cuda" if torch.cuda.is_available() else "cpu"
    if name == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("PyTorch does not see a GPU; use --device cpu")
    device = torch.device(name)
    log(f"torch engine on {torch.cuda.get_device_name(0) if name == 'cuda' else 'the CPU'}")

    models, regions = None, None
    if options.models:
        from .judge import Models

        models = Models.load(reference, device, options.clip_weight, log)
        if models and options.sam and options.builder != "greedy":
            regions = models.regions(options.search.res, log)

    def engine(target: Array, config: SearchConfig, weight: Array) -> tuple[list[Layer], Array]:
        return torch_search.search(
            target,
            config,
            options.torch,
            weight,
            device,
            regions=regions,
            spots=spots,
            perceptual=models.dino.sibling() if models else None,
            progress=_reporter(target, log),
        )

    return models, engine
