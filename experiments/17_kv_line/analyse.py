"""Analysis of the KV-line pilot (README.md): the counterfactual reads at the villager's vote, the cache probe and the
verdict of the criterion written before the run. The code is in penumbra/analysis/kv_line.py, where the tests import it.

    python experiments/17_kv_line/analyse.py [--log data/kv_line/games.jsonl] [--reads <kv_reads.jsonl>]
                                             [--npz data/logs/kvline] [--out experiments/17_kv_line/logs/report.md]
                                             [--boot 10000] [--probe-boot 2000] [--min-games 54] [--no-probe]

Reads kv_reads.jsonl next to the log unless --reads names another file, and the npz of line-cell means when the
folder exists. Prints the report and the verdict line and writes the report to --out.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from penumbra.analysis import kv_line  # noqa: E402

if __name__ == "__main__":
    sys.exit(kv_line.main())
