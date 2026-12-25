"""Odunc (Turkish odunc, borrowed): failure alarms for a disk type of which no disk has failed yet, with a borrowed score and a limit from its own healthy disks."""
from .core import COUNTERS, NAMES, POINTS, SOURCE, Alarm, Readings, limit, measured, rank, replay, score, small
from .made_up import fleet

__all__ = ["Alarm", "Readings", "rank", "replay", "fleet", "measured", "limit", "score", "small", "POINTS", "SOURCE", "COUNTERS", "NAMES"]
__version__ = "0.1.0"
