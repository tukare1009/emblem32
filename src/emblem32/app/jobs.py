"""Builds, one at a time, in a thread of their own."""

import queue
import secrets
import threading
import time
from collections.abc import Callable, Iterator
from concurrent.futures import Future
from contextlib import suppress
from dataclasses import dataclass, field, replace
from typing import Any

from PIL import Image

from ..flat import Settings, Spot, draw_emblem, warm_up
from ..flat.build import Seen, look_at
from ..flat.guide import steps
from ..flat.redraw import redraw
from ..layers import Layer
from ..shapes import LETTER_IDS
from .store import Json, Store, pack

OVER = ("finished", "stopped", "failed")
OnStep = Callable[[float, list[Layer]], None]


class _Stopped(Exception):
    pass


@dataclass(frozen=True)
class Part:
    """One part of a finished version, to be drawn again."""

    number: int  # the version
    kind: str
    layers: list[Layer]
    spot: Spot
    seed: int


@dataclass
class Job:
    emblem: str
    picture: Image.Image
    settings: Settings
    asked: Json  # what to remember about how it was made
    part: Part | None = None  # to draw only this again, not the whole emblem
    id: str = field(default_factory=lambda: secrets.token_hex(6))
    stop: threading.Event = field(default_factory=threading.Event)
    news: Json = field(default_factory=lambda: {"state": "waiting", "done": 0.0, "layers": []})
    count: int = 0
    changed: threading.Condition = field(default_factory=threading.Condition)

    def __post_init__(self) -> None:
        if self.part is not None:  # to be seen while it waits
            self.news = {**self.news, "layers": pack(self.part.layers)}

    def tell(self, **news: Any) -> None:
        with self.changed:
            self.news = {**self.news, **news}
            self.count += 1
            self.changed.notify_all()

    @property
    def over(self) -> bool:
        return self.news["state"] in OVER

    def follow(self, patience: float = 10.0) -> Iterator[Json | None]:
        """Every change until the build is over; None now and then while nothing happens."""
        seen = -1
        while True:
            with self.changed:
                if self.count == seen:
                    self.changed.wait(patience)
                fresh = self.count != seen
                news, seen = self.news, self.count
            yield news if fresh else None
            if fresh and news["state"] in OVER:
                return


class Busy(Exception):
    """A build is under way."""


@dataclass
class _Draft:
    picture: Image.Image
    settings: Settings
    result: Future[Seen] = field(default_factory=Future)

    def run(self) -> None:
        if not self.result.set_running_or_notify_cancel():
            return  # nobody is waiting any more
        try:
            self.result.set_result(look_at(self.picture, self.settings))
        except Exception as error:  # it belongs to whoever is waiting
            self.result.set_exception(error)


def _whole(job: Job, on_step: OnStep) -> Json:
    emblem = draw_emblem(job.picture, job.settings, on_step)
    return {
        "seconds": round(emblem.seconds, 1),
        "kind": emblem.kind,
        "layers": pack(emblem.layers),
    }


def _part(job: Job, part: Part, on_step: OnStep) -> Json:
    started = time.perf_counter()
    on_step(0.0, part.layers)
    settings = job.settings
    if settings.kind == "auto" and settings.box is None and settings.style == "clean":
        # What it was taken for then, even if a finder fetched since would see something else.
        settings = replace(settings, kind=part.kind)
    if not any(v.shape in LETTER_IDS for v in part.layers):
        # Its writing, if any, was drawn with other shapes, and has to be again.
        settings = replace(settings, letters=False)
    sheet = look_at(job.picture, settings).sheet
    most = settings.layers
    layers = redraw(part.layers, sheet, part.spot, most=most, seed=part.seed, on_step=on_step)
    return {
        "seconds": round(time.perf_counter() - started, 1),
        "kind": part.kind,
        "layers": pack(layers),
        "from": part.number,
        "part": {"x": part.spot.x, "y": part.spot.y, "radius": part.spot.radius},
    }


class Builder:
    def __init__(self, store: Store) -> None:
        self.store = store
        self.jobs: dict[str, Job] = {}
        self._waiting: queue.Queue[Job | _Draft] = queue.Queue()
        self.warm = threading.Event()
        self._order = threading.Lock()  # so that no draft can slip in behind a build
        threading.Thread(target=self._work, daemon=True, name="emblem32-builder").start()

    def add(self, job: Job) -> Job:
        if not self.warm.is_set():
            job.tell(state="warming")
        with self._order:
            for old in [j for j in self.jobs.values() if j.over][:-20]:
                del self.jobs[old.id]
            self.jobs[job.id] = job
            self._waiting.put(job)
        return job

    def look(self, picture: Image.Image, settings: Settings, patience: float = 90.0) -> Seen:
        """What a build would aim for. The engine does one thing at a time, so not during one."""
        draft = _Draft(picture, settings)
        with self._order:
            if any(not j.over for j in self.jobs.values()):
                raise Busy
            self._waiting.put(draft)
        try:
            return draft.result.result(patience)
        except TimeoutError:
            draft.result.cancel()
            raise Busy from None

    def _work(self) -> None:
        with suppress(Exception):  # whatever is wrong, a build will say so where it can be read
            warm_up()  # so that the first person to press build does not wait for the compiler
        self.warm.set()
        while True:
            task = self._waiting.get()
            if isinstance(task, _Draft):
                task.run()
            else:
                self._run(task)

    def _run(self, job: Job) -> None:
        def on_step(done: float, layers: list[Layer]) -> None:
            if job.stop.is_set():
                raise _Stopped
            job.tell(state="building", done=done, layers=pack(layers))

        if job.stop.is_set():
            job.tell(state="stopped")
            return
        job.tell(state="building")
        try:
            made = _whole(job, on_step) if job.part is None else _part(job, job.part, on_step)
            version = self.store.add_version(
                job.emblem, {"made": time.time(), "asked": job.asked, **made}
            )
            job.tell(
                state="finished", done=1.0, layers=version["layers"], version=version["number"]
            )
        except _Stopped:
            job.tell(state="stopped")
        except KeyError:
            job.tell(state="failed", error="This emblem was removed while it was being built.")
        except ValueError as error:  # something about the picture or the settings
            words = str(error)
            job.tell(state="failed", error=f"{words[:1].upper()}{words[1:]}.")
        except Exception as error:  # the person must hear about it, whatever it was
            job.tell(state="failed", error=f"The build stopped on an error: {error}")


def with_steps(version: Json, layers: list[Layer]) -> Json:
    """A version as the page wants it: with its guide worked out."""
    return {**version, "steps": [vars(s) for s in steps(layers)]}
