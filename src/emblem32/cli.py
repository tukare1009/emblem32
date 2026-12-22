"""Command line: emblem32 IMAGE [-o DIR] [options]."""

import argparse
import sys
import time
from pathlib import Path

from .focus import FeatureSpot
from .layers import MAX_LAYERS, MAX_RES, SearchConfig
from .pipeline import PALETTE_COLORS, POLYGON_COLORS, Options, build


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
        "with a guide for placing each one.",
        formatter_class=_Formatter,
    )
    config, options = SearchConfig(), Options()
    p.add_argument("image", type=Path, help="source image")
    p.add_argument("-o", "--outdir", type=Path, help="output folder (default: <image>_emblem)")
    p.add_argument(
        "--engine", choices=("cpu", "torch"), default=options.engine, help="which search to run"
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
        default=options.colors,
        metavar="N",
        help="flatten to N colors first; 0 matches the raw image "
        f"(default: {PALETTE_COLORS} for flat art, {POLYGON_COLORS} when redrawing as polygons)",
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
        help="extra attention at this spot, in percent; repeatable",
    )
    look.add_argument(
        "--no-faces", action="store_true", help="do not look for a face to zoom to and focus on"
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


def main(argv: list[str] | None = None) -> int:
    p = parser()
    args = p.parse_args(argv)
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

    if args.image.is_dir():
        print(f"emblem32: {args.image} is a folder, not an image", file=sys.stderr)
        return 1
    outdir = args.outdir or args.image.with_name(args.image.stem + "_emblem")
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
