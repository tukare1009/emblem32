"""Build every benchmark picture with the installed command line.

python benchmark/run.py RUN [--only cat fox] [-- OPTIONS]

Writes RUN/<picture>/ as `emblem32` does, and RUN/times.json. Finished pictures are skipped,
so a stopped run can be carried on. Anything after -- goes to emblem32, such as --engine cpu.
"""

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

IMAGES = Path(__file__).parent / "images"


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("run", type=Path)
    p.add_argument("--only", nargs="+", metavar="PICTURE")
    own = sys.argv[1:]
    options = []
    if "--" in own:
        at = own.index("--")
        own, options = own[:at], own[at + 1 :]
    args = p.parse_args(own)
    pictures = {f.stem: f for f in sorted(IMAGES.glob("*.webp"))}
    if unknown := set(args.only or ()) - set(pictures):
        p.error(f"no such picture: {', '.join(sorted(unknown))}")
    args.run.mkdir(parents=True, exist_ok=True)
    log = args.run / "times.json"
    times = json.loads(log.read_text()) if log.exists() else {}
    for name, source in pictures.items():
        if name in times or (args.only and name not in args.only):
            continue
        command = [sys.executable, "-m", "emblem32", str(source), "-o", str(args.run / name)]
        started = time.perf_counter()
        subprocess.run([*command, *options], check=True)
        times[name] = round(time.perf_counter() - started, 1)
        log.write_text(json.dumps(times, indent=1))


if __name__ == "__main__":
    main()
