"""Builds, one at a time, in a thread of their own."""

import queue
import secrets
import threading
import time
from collections.abc import Iterator
from contextlib import suppress
from dataclasses import dataclass, field
from typing import Any

from PIL import Image

from ..flat import Settings, draw_emblem, warm_up
from ..flat.guide import steps
from ..layers import Layer
from .store import Json, Store, pack

OVER = ("finished", "stopped", "failed")


class _Stopped(Exception):
    pass


@dataclass
class Job:
    emblem: str
    picture: Image.Image
    settings: Settings
    asked: Json  # what to remember about how it was made
    id: str = field(default_factory=lambda: secrets.token_hex(6))
    stop: threading.Event = field(default_factory=threading.Event)
    news: Json = field(default_factory=lambda: {"state": "waiting", "done": 0.0, "layers": []})
    count: int = 0
    changed: threading.Condition = field(default_factory=threading.Condition)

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


class Builder:
    def __init__(self, store: Store) -> None:
        self.store = store
        self.jobs: dict[str, Job] = {}
        self._waiting: queue.Queue[Job] = queue.Queue()
        self.warm = threading.Event()
        threading.Thread(target=self._work, daemon=True, name="emblem32-builder").start()

    def add(self, job: Job) -> Job:
        for old in [j for j in self.jobs.values() if j.over][:-20]:
            del self.jobs[old.id]
        self.jobs[job.id] = job
        if not self.warm.is_set():
            job.tell(state="warming")
        self._waiting.put(job)
        return job

    def _work(self) -> None:
        with suppress(Exception):  # whatever is wrong, a build will say so where it can be read
            warm_up()  # so that the first person to press build does not wait for the compiler
        self.warm.set()
        while True:
            self._run(self._waiting.get())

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
            emblem = draw_emblem(job.picture, job.settings, on_step)
            version = self.store.add_version(
                job.emblem,
                {
                    "made": time.time(),
                    "seconds": round(emblem.seconds, 1),
                    "kind": emblem.kind,
                    "asked": job.asked,
                    "layers": pack(emblem.layers),
                },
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
