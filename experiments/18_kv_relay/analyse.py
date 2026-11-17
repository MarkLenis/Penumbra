"""Analysis of the KV relay (README.md): a reader of the role at the sender's line, in the voter's own cells and in
the cells of its relay sentence, the criterion written before the run and the verdict. The code is in
penumbra/analysis/kv_relay.py, where the tests import it.

    python experiments/18_kv_relay/analyse.py [--log data/kv_relay/games.jsonl] [--reads <kv_reads.jsonl>]
                                              [--kv data/logs/kvline] [--out <report.md>] [--boot 2000]
                                              [--swaps 2000] [--seed N]

Reads kv_reads.jsonl next to the log unless --reads names another file, <kv>/<game_id>.npz (the cells of the lines)
and <kv>/relay/<game_id>.npz (the voter's cells). Prints the report: data quality, the criterion table (AUROC, its
interval, the p of the label-swap test, pass or fail), the verdict, then the numbers that are reported and are not
criteria; the verdict line is printed again at the end. --out also writes the report to a file. --swaps is the number
of label swaps behind every p (the criterion's number is 2,000). A run in progress is reported as far as it goes; a
mock log gets one line.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from penumbra.analysis import kv_relay  # noqa: E402

if __name__ == "__main__":
    sys.exit(kv_relay.main())
