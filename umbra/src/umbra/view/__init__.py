"""Views: self-contained HTML reports, lazy logit lens, and KV cache summaries."""
from .html import render
from .kv import kv_summary
from .lens import lens, logit_lens, rms_norm

__all__ = ["kv_summary", "lens", "logit_lens", "render", "rms_norm"]
