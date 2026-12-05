"""Masks: concept erasure (re-exported from ``umbra.measure.erase``)."""

from ..measure.erase import LEACE, MeanErase

MASKS = ("cut", "erase", "reencode")

__all__ = ["LEACE", "MeanErase", "MASKS"]
