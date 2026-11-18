"""The explainer site's areas (docs/site_design.md, "Areas and owners"): umbra-website/src/penumbra/ and
umbra-website/src/umbra/ import only from themselves and src/shared/, and every top-level key of the words is in
exactly one area's en.json. No Node needed."""

import json
import re
from pathlib import Path

import pytest

SRC = Path(__file__).resolve().parents[1] / "umbra-website" / "src"
AREAS = ("shared", "penumbra", "umbra")
IMPORT = re.compile(r"""(?:^|\n)\s*(?:import|export)\b[^'"]*?from\s*["']([^"']+)["']|(?:^|\n)\s*import\s*["']([^"']+)["']""")

pytestmark = pytest.mark.skipif(not SRC.exists(), reason="the site is not in this checkout")


def imports(path):
    text = path.read_text(encoding="utf-8")
    return [a or b for a, b in IMPORT.findall(text)]


def area_of(path):
    rel = path.relative_to(SRC).parts
    return rel[0] if rel[0] in AREAS else None


def test_areas_import_only_themselves_and_shared():
    wrong = []
    for path in SRC.rglob("*.ts*"):
        area = area_of(path)
        if area is None:
            continue  # main.tsx: the shell brings the areas together
        for spec in imports(path):
            if not spec.startswith("."):
                continue  # a package
            target = (path.parent / spec).resolve()
            try:
                other = target.relative_to(SRC.resolve()).parts[0]
            except ValueError:
                wrong.append(f"{path.relative_to(SRC)} imports {spec}, outside src/")
                continue
            allowed = {area} if area == "shared" else {area, "shared"}
            if other not in allowed:
                wrong.append(f"{path.relative_to(SRC)} imports {spec} ({other})")
    assert not wrong, "\n".join(wrong)


def test_the_parser_sees_imports():
    found = imports(SRC / "main.tsx")
    assert "./penumbra" in found and "./umbra" in found and "./shared/theme/tokens.css" in found


def test_every_key_of_the_words_is_in_one_area():
    seen = {}
    for area in AREAS:
        for key in json.loads((SRC / area / "content" / "en.json").read_text(encoding="utf-8")):
            seen.setdefault(key, []).append(area)
    twice = {k: v for k, v in seen.items() if len(v) > 1}
    assert not twice, twice
    assert {"pages", "navbar", "intro"} <= {k for k, v in seen.items() if v == ["shared"]}
