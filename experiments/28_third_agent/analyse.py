"""The third agent (README.md): a reader of the role at each step of the path and the verdict by the criterion written
before the run. The code is penumbra/analysis/kv_third.py.

    python experiments/28_third_agent/analyse.py --log data/third_agent/games.jsonl --kv data/logs/kvline \
        --out experiments/28_third_agent/logs/report.md
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from penumbra.analysis.kv_third import main  # noqa: E402

if __name__ == "__main__":
    sys.exit(main())
