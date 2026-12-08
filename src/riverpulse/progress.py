"""Progress for the slow parts: CDS queues, a 108 MB river network, hundreds of frames.

A progress bar is not worth a required dependency, so the default is a plain line on
stderr and `tqdm` is used only when it is installed and the caller has not supplied their
own sink. Passing `progress=` hands the fraction to a callable instead, which is how a
notebook or a Shiny front-end routes it somewhere other than a terminal.
"""
from __future__ import annotations

import sys
from typing import Callable


class Reporter:
    """Reports a fraction of the way through a named operation."""

    def __init__(self, label: str, total: int | None = None,
                 progress: Callable[[float], None] | None = None, stream=None):
        self.label = label
        self.total = total
        self._sink = progress
        self._stream = stream
        self.n = 0
        self._bar = None
        if self._sink is None and self._stream is None:
            self._bar = _tqdm_bar(label, total)

    def _stderr(self):
        return self._stream if self._stream is not None else sys.stderr

    def update(self, n: int = 1) -> None:
        self.n += n
        if self._sink is not None:
            self._sink(self.fraction)
            return
        if self._bar is not None:
            self._bar.update(n)
            return
        total = f"/{self.total}" if self.total else ""
        print(f"\r{self.label} {self.n}{total}", end="", file=self._stderr(), flush=True)

    @property
    def fraction(self) -> float:
        if not self.total:
            return 1.0
        return min(self.n / self.total, 1.0)

    def done(self) -> None:
        if self._sink is not None:
            self._sink(1.0)
            return
        if self._bar is not None:
            self._bar.close()
            self._bar = None
            return
        print("", file=self._stderr(), flush=True)

    def __enter__(self) -> "Reporter":
        return self

    def __exit__(self, *exc) -> None:
        self.done()


def _tqdm_bar(label: str, total: int | None):
    try:
        from tqdm import tqdm
    except ImportError:
        return None
    return tqdm(total=total, desc=label, unit="", leave=False)


def report(label: str, total: int | None = None,
           progress: Callable[[float], None] | None = None) -> Reporter:
    """Start reporting on a long operation."""
    return Reporter(label, total=total, progress=progress)
