"""Command line: `emblem32 app`, or `emblem32 IMAGE [-o DIR] [options]`."""

import argparse
import sys
import time
from pathlib import Path

from .focus import FeatureSpot
from .kinds import KINDS, PALETTES, STYLES
from .layers import MAX_LAYERS, MAX_RES, SearchConfig
from .pipeline import PALETTE_COLORS, POLYGON_COLORS, Options, build
from .simplify import load_image, square, within_reason


class _Formatter(argparse.HelpFormatter):
    """Show defaults, except where there is nothing to show."""

    def _get_help_string(self, action: argparse.Action) -> str | None:
        if action.help and action.default not in (None, False, [], argparse.SUPPRESS):
            return f"{action.help} (default: %(default)s)"
        return action.help


def _spot(text: str) -> FeatureSpot:
    try:
        return FeatureSpot.parse(text)
    except ValueError as error:
        raise argparse.ArgumentTypeError(str(error)) from None


def _say(line: str) -> None:
    """Print, escaping what the output's encoding cannot show (redirected Windows output)."""
    encoding = sys.stdout.encoding or "utf-8"
    print(line.encode(encoding, "backslashreplace").decode(encoding), flush=True)


def _box(text: str) -> tuple[float, float, float, float]:
    try:
        left, top, right, bottom = (float(part) / 100 for part in text.split(","))
    except ValueError:
        raise argparse.ArgumentTypeError(f"expected four numbers, got {text!r}") from None
    if not (0 <= left < right <= 1 and 0 <= top < bottom <= 1):
        raise argparse.ArgumentTypeError(f"{text!r} is not a box inside the picture")
    return left, top, right, bottom


def _at_least(low: int) -> type[int]:
    def parse(text: str) -> int:
        value = int(text)
        if value < low:
            raise argparse.ArgumentTypeError(f"must be at least {low}")
        return value

    parse.__name__ = "int"
    return parse  # type: ignore[return-value]


def parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="emblem32",
        description=f"Rebuild an image as at most {MAX_LAYERS} emblem-editor shapes, "
        "with a guide for placing each one. `emblem32 app` opens the app instead.",
        formatter_class=_Formatter,
    )
    config, options = SearchConfig(), Options()
    p.add_argument("image", type=Path, help="source image")
    p.add_argument("-o", "--outdir", type=Path, help="output folder (default: <image>_emblem)")
    p.add_argument(
        "--engine",
        choices=("flat", "cpu", "torch"),
        default="flat",
        help="flat composes a clean emblem; cpu and torch chase the closest match",
    )
    p.add_argument(
        "--device",
        choices=("auto", "cuda", "cpu"),
        default=options.device,
        help="where the torch engine runs",
    )
    p.add_argument(
        "--seed", type=int, default=options.seed, help="same seed, same build (on a CPU)"
    )
    p.add_argument(
        "--best-of",
        type=_at_least(1),
        default=1,
        metavar="N",
        help="build with N seeds and keep the best",
    )
    p.add_argument(
        "--layers",
        type=int,
        default=config.layers,
        metavar="N",
        help=f"most layers to use, up to {MAX_LAYERS}",
    )
    p.add_argument(
        "--res",
        type=int,
        default=config.res,
        help=f"working resolution, from 16 to {MAX_RES}",
    )

    look = p.add_argument_group("what to match")
    look.add_argument(
        "--colors",
        type=int,
        metavar="N",
        help="most colors (flat: chosen by kind of picture; other engines: "
        f"{PALETTE_COLORS} for flat art, {POLYGON_COLORS} when redrawing as polygons, "
        "0 to match the raw image)",
    )
    look.add_argument(
        "--simplify",
        choices=("auto", "polygons", "palette"),
        default=options.simplify,
        help="polygons redraws the image, palette only reduces its colors; "
        "auto picks palette for flat art",
    )
    look.add_argument(
        "--edge-weight", type=float, default=options.edge_weight, help="extra attention on edges"
    )
    look.add_argument(
        "--focus",
        type=_spot,
        action="append",
        default=[],
        metavar="X,Y[,RADIUS[,GAIN]]",
        help="extra attention at this spot, in percent; GAIN is 8 unless given; repeatable",
    )
    look.add_argument(
        "--no-faces", action="store_true", help="do not look for a face to zoom to and focus on"
    )

    flat = p.add_argument_group("flat engine")
    flat.add_argument("--effort", choices=("quick", "full"), default="full")
    flat.add_argument(
        "--detail", type=float, default=0.5, help="from 0, the boldest, to 1, the finest"
    )
    flat.add_argument(
        "--kind",
        choices=("auto", *KINDS),
        default="auto",
        help="what the picture shows: a human face, a photo with one subject, a drawing, or a "
        "scene, which is used whole",
    )
    flat.add_argument(
        "--style",
        choices=STYLES,
        default="clean",
        help="clean draws things part by part in their own colors; cartoon draws a face in whole, "
        "plain parts with larger features; art draws a face as light and shadow, in the colors of "
        "a poster",
    )
    flat.add_argument("--palette", choices=tuple(PALETTES), default="ember", help="art: the poster")
    flat.add_argument(
        "--mustache",
        action=argparse.BooleanOptionalAction,
        help="art: draw a mustache, or not (default: if the face has one)",
    )
    flat.add_argument(
        "--halves",
        choices=("auto", "match", "free"),
        default="auto",
        help="match makes the left and right halves mirror each other",
    )
    flat.add_argument(
        "--letters",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="set writing in the picture in the editor's own letters and digits",
    )
    flat.add_argument(
        "--parts",
        action="store_true",
        help="photo: draw the subject by its parts, not by its light; needs emblem32[parts]",
    )
    flat.add_argument(
        "--fetch-parts",
        action="store_true",
        help="download the model that finds parts, 45 MB, once",
    )
    flat.add_argument(
        "--subject",
        type=_box,
        metavar="LEFT,TOP,RIGHT,BOTTOM",
        help="where the subject is, in percent, if it is found wrongly",
    )
    flat.add_argument(
        "--fetch-finder",
        action="store_true",
        help="download the models that find subjects, faces and writing in pictures, 61 MB, once",
    )

    cpu = p.add_argument_group("cpu engine and final refinement")
    cpu.add_argument(
        "--candidates",
        type=_at_least(1),
        default=config.n_random,
        metavar="N",
        help="random candidates per layer",
    )
    cpu.add_argument(
        "--refine-passes",
        type=_at_least(0),
        default=config.refine_passes,
        metavar="N",
        help="sweeps over the finished stack; the torch engine does at most 1",
    )
    cpu.add_argument(
        "--refine-steps",
        type=_at_least(0),
        default=config.refine_pass_steps,
        metavar="N",
        help="steps per layer in each sweep",
    )
    cpu.add_argument("--outline-shapes", action="store_true", help="allow outline-only shapes")

    torch = p.add_argument_group("torch engine")
    torch.add_argument(
        "--builder",
        choices=("auto", "structure", "greedy"),
        default=options.builder,
        help="structure paints large regions first, greedy follows the error, "
        "auto alternates between attempts",
    )
    torch.add_argument(
        "--pool",
        type=_at_least(4),
        default=150_000,
        metavar="N",
        help="up to this many random candidates per layer; only feature layers use them all",
    )
    torch.add_argument(
        "--survivors", type=_at_least(1), default=768, metavar="N", help="candidates kept to mutate"
    )
    torch.add_argument(
        "--rounds",
        type=_at_least(0),
        default=64,
        metavar="N",
        help="most mutation rounds per layer",
    )
    torch.add_argument(
        "--thorough",
        action="store_true",
        help="full budget for every layer the search fills, no early stop",
    )
    torch.add_argument(
        "--no-models",
        action="store_true",
        help="skip DINOv2, CLIP and SAM even if transformers is installed",
    )
    return p


def _open_app(argv: list[str]) -> int:
    p = argparse.ArgumentParser(
        prog="emblem32 app",
        description="Open the app in a browser. It listens on this computer only.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("--port", type=int, default=8732)
    home = Path.home() / ".emblem32"
    p.add_argument("--folder", type=Path, default=home, help="where emblems are kept")
    p.add_argument(
        "--phone-address",
        default="",
        metavar="ADDRESS",
        help="this computer's address on the home network, if the phone panel shows a wrong one",
    )
    p.add_argument("--no-browser", action="store_true", help="only print the address")
    args = p.parse_args(argv)
    from .app import serve

    try:
        serve(args.folder, args.port, address=args.phone_address, open_browser=not args.no_browser)
    except OSError as error:
        print(f"emblem32: {error}. Is it already running? Try --port.", file=sys.stderr)
        return 1
    return 0


ART_ONLY = ("palette", "mustache")
CLEAN_ONLY = ("detail", "halves", "subject", "parts", "letters")
IDLE = {"clean": ART_ONLY, "cartoon": (*ART_ONLY, *CLEAN_ONLY), "art": ("colors", *CLEAN_ONLY)}
FLAT_ONLY = (
    "effort",
    "detail",
    "kind",
    "halves",
    "subject",
    "parts",
    "letters",
    "fetch_finder",
    "fetch_parts",
    "style",
    *ART_ONLY,
)
SHARED = ("image", "outdir", "engine", "seed", "layers", "colors", "focus")


def _check_flags(p: argparse.ArgumentParser, args: argparse.Namespace) -> None:
    """Refuse an option the chosen engine would ignore."""
    flat = args.engine == "flat"
    for name, value in vars(args).items():
        if name in SHARED or value == p.get_default(name):
            continue
        if (name in FLAT_ONLY) != flat:
            flag = "--" + name.replace("_", "-")
            other = "--engine cpu or torch" if flat else "the flat engine"
            p.error(f"{flag} only works with {other}")
    if flat:
        for name in IDLE[args.style]:
            if getattr(args, name) != p.get_default(name):
                p.error(f"--{name} means nothing to the {args.style} style")


def _draw_flat(args: argparse.Namespace, outdir: Path) -> int:
    from .flat import Settings, Spot, draw_emblem
    from .flat.face import can_run, face_models, fetch_face_models
    from .flat.parts import fetch_parts
    from .flat.subject import fetch_model, model_path
    from .flat.text import fetch_reader, has_reader
    from .flat.write import write_emblem

    settings = Settings(
        layers=args.layers,
        colors=args.colors or 0,
        detail=args.detail,
        kind=args.kind,
        style=args.style,
        palette=args.palette,
        mustache=args.mustache,
        mirror={"auto": None, "match": True, "free": False}[args.halves],
        letters=args.letters,
        parts=args.parts,
        box=args.subject,
        spots=tuple(Spot(s.x / 100, s.y / 100, s.radius / 100, s.gain * 3 / 8) for s in args.focus),
        effort=args.effort,
        seed=args.seed,
    )
    try:
        if args.fetch_finder:
            fetch_model()
            fetch_face_models()
            fetch_reader()
        if args.fetch_parts:
            fetch_parts()
        emblem = draw_emblem(square(within_reason(load_image(args.image))), settings)
        write_emblem(emblem, args.image.stem, outdir)
    except MemoryError:
        print("emblem32: not enough memory", file=sys.stderr)
        return 1
    except (OSError, ValueError) as error:
        print(f"emblem32: {error}", file=sys.stderr)
        return 1
    lacking = model_path() is None or (can_run() and face_models() is None)
    if emblem.kind != "drawing" and lacking:
        _say("Photographs come out better with the finder of subjects and faces: add")
        _say("--fetch-finder once.")
    elif (
        settings.letters
        and settings.style == "clean"
        and emblem.kind != "face"
        and not (settings.mirror or has_reader())
    ):
        _say("Writing is set in the game's own letters once --fetch-finder has been added.")
    _say(
        f"{len(emblem.layers)} layers, {len(emblem.colors)} colors, a {emblem.kind}, "
        f"{emblem.seconds:.0f}s -> {outdir}"
    )
    return 0


def main(argv: list[str] | None = None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    if argv[:1] == ["app"]:
        return _open_app(argv[1:])
    p = parser()
    args = p.parse_args(argv)
    _check_flags(p, args)
    if args.image.is_dir():
        print(f"emblem32: {args.image} is a folder, not an image", file=sys.stderr)
        return 1
    outdir = args.outdir or args.image.with_name(args.image.stem + "_emblem")
    if args.engine == "flat":
        try:
            return _draw_flat(args, outdir)
        except ValueError as error:
            p.error(str(error))
    torch_config = None
    try:
        if args.engine == "torch":
            try:
                from .torch_search import TorchConfig
            except ImportError as error:
                p.error(f"the torch engine needs the 'torch' extra ({error.name} is missing)")
            torch_config = TorchConfig(
                pool=args.pool,
                survivors=args.survivors,
                rounds=args.rounds,
                thorough=args.thorough,
            )
        options = Options(
            engine=args.engine,
            device=args.device,
            seed=args.seed,
            best_of=args.best_of,
            builder=args.builder,
            colors=args.colors,
            simplify=args.simplify,
            edge_weight=args.edge_weight,
            spots=args.focus,
            find_faces=not args.no_faces,
            models=not args.no_models,
            search=SearchConfig(
                layers=args.layers,
                res=args.res,
                outlines=args.outline_shapes,
                n_random=args.candidates,
                refine_passes=args.refine_passes,
                refine_pass_steps=args.refine_steps,
            ),
            torch=torch_config,
        )
    except ValueError as error:
        p.error(str(error))

    start = time.perf_counter()
    try:
        result = build(args.image, options, outdir, log=_say)
    except MemoryError:
        print("emblem32: not enough memory; try fewer candidates", file=sys.stderr)
        return 1
    except (OSError, RuntimeError) as error:
        print(f"emblem32: {error}", file=sys.stderr)
        return 1
    _say(
        f"{len(result.layers)} layers, rmse {result.rmse:.2f}, seed {result.seed}, "
        f"{time.perf_counter() - start:.0f}s -> {outdir}"
    )
    return 0
