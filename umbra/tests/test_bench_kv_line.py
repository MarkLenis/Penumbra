"""The reader numbers of umbra/sources/kv_reader/results.txt, recomputed on the real tensors.

Needs the cells of the KV-line pilot (branch kv-line-data): UMBRA_KV_LINE=<folder with tensors/> python -m pytest
-m data. UMBRA_KV_READS defaults to data/kv_line/kv_reads.jsonl of this checkout.
"""

import os
from pathlib import Path

import pytest

from umbra.bench import kv_line
from umbra.capture import penumbra_kv

ROOT = Path(__file__).resolve().parents[2]


@pytest.mark.data
def test_results_txt_numbers():
    kv = os.environ.get("UMBRA_KV_LINE")
    if not kv:
        pytest.skip("UMBRA_KV_LINE is not set")
    reads = os.environ.get("UMBRA_KV_READS", str(ROOT / "data" / "kv_line" / "kv_reads.jsonl"))
    rows = kv_line.compare(kv_line.run(penumbra_kv.load(kv, reads)))
    assert len(rows) == len(kv_line.EXPECTED)
    bad = [(name, exp, round(got, 3)) for name, exp, got, _, ok, _ in rows if not ok]
    assert not bad, bad
