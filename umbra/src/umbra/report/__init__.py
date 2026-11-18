"""Reports: the residual-leak certificate of a mask, and the HTML page of any report (audit, scan, certificate)."""

from .certificate import certificate
from .html import render

__all__ = ["certificate", "render"]
