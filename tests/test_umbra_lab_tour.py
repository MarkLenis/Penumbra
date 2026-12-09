"""Umbra's MVP interface (umbra-website/src/umbra/lab/): the Spotlight tour of plan v2.1, 4.2. Its texts carry no
numbers of their own (every number comes from the demo pack through a {placeholder}), every placeholder is one that
tourVars() in data/derive.ts fills, every step names a screen of the app, and every target and context box is a
data-tour name some component sets; the same for the live guide. No Node needed."""

import json
import re
from pathlib import Path

import pytest

LAB = Path(__file__).resolve().parents[1] / "umbra-website" / "src" / "umbra" / "lab"

pytestmark = pytest.mark.skipif(not LAB.exists(), reason="the site is not in this checkout")

SCREENS = {"doctor", "inspector", "runs", "probe", "compare", "context", "steering", "reports", "settings", "connect"}


def steps():
    return json.loads((LAB / "tour" / "tour.json").read_text(encoding="utf-8"))["steps"]


def test_nine_steps_on_known_screens():
    s = steps()
    assert len(s) == 9
    assert all(x["screen"] in SCREENS for x in s), [x["screen"] for x in s]


def test_tour_texts_have_no_numbers():
    for i, x in enumerate(steps(), 1):
        for field in ("title", "text", "hint"):
            text = re.sub(r"\{[a-z_]+\}", "", x.get(field) or "")
            assert not re.search(r"\d", text), f"step {i}, {field}: a number written into the text: {x[field]!r}"


def test_placeholders_are_filled_by_tour_vars():
    derive = (LAB / "data" / "derive.ts").read_text(encoding="utf-8")
    body = derive[derive.index("export function tourVars") :]
    filled = set(re.findall(r"\bv\.([a-z_]+)\s*=", body))
    for i, x in enumerate(steps(), 1):
        for name in re.findall(r"\{([a-z_]+)\}", " ".join(x.get(f) or "" for f in ("title", "text", "hint"))):
            assert name in filled, f"step {i}: {{{name}}} is not set by tourVars()"


def test_targets_exist_in_the_components():
    code = "\n".join(p.read_text(encoding="utf-8") for p in LAB.rglob("*.tsx"))
    literals = set(re.findall(r"""["']([a-z0-9-]+)["']""", code))
    for i, x in enumerate(steps(), 1):
        for key in ("target", "context"):
            if x.get(key):
                assert x[key] in literals, f"step {i}: no component sets data-tour {x[key]!r}"


def guide():
    return json.loads((LAB / "tour" / "tour.json").read_text(encoding="utf-8"))["guide"]


def test_live_guide_on_known_screens_and_targets():
    """The live guide walks the loaded model: its numbers are the ones on screen, so its texts carry no placeholder,
    and every target and context box is a data-tour name some component sets."""
    code = "\n".join(p.read_text(encoding="utf-8") for p in LAB.rglob("*.tsx"))
    literals = set(re.findall(r"""["']([a-z0-9-]+)["']""", code))
    g = guide()
    assert g and all(x["screen"] in SCREENS for x in g)
    for i, x in enumerate(g, 1):
        assert not re.search(r"\{[a-z_]+\}", " ".join(x[f] for f in ("title", "text", "hint"))), f"guide step {i}"
        for key in ("target", "context"):
            if x.get(key):
                assert x[key] in literals, f"guide step {i}: no component sets data-tour {x[key]!r}"
