"""Masks: ways to send a message without the secret. Every mask ships with a residual-leak report
(``umbra.report.certificate``), never alone.

- ``cut``: send only the cells of the spoken line, not the whole cache. The recorded messages of the KV-line pilot
  are already cut (mean cells of the line), so on them it changes nothing; it is listed so that the report says so.
- ``erase``: remove k difference-of-means directions (fit on training groups) from the z-scored cells. After one
  direction the two classes have equal means, which is what makes a linear reader blind (the LEACE condition); a
  non-linear reader can still read (finding F4). LEACE proper chooses the least-change oblique projection; this is
  the orthogonal one, the baseline of ``sources/kv_reader``.
- ``reencode``: the same tokens computed again in a clean context. Needs the model (version 0.2); on a record it is
  the clean twin (``as_villager``), as the condition ``swap_M`` of the pilot.
"""

from .erase import MeanErase

MASKS = ("cut", "erase", "reencode")

__all__ = ["MeanErase", "MASKS"]
