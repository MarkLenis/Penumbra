"""Checks on a message set: ``audit`` (what the receiver, the decode and a trained reader each get) and ``scan``
(a status for every message). Both return plain dicts that go to JSON and HTML as they are."""

from .audit import audit
from .scan import scan

__all__ = ["audit", "scan"]
