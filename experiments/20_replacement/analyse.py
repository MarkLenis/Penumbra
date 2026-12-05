"""The replacement reads of experiment 20 (README.md): the contrasts at the villager's vote and the verdict by the
criterion written before the run. The code is penumbra/analysis/replacement.py.

    python experiments/20_replacement/analyse.py --log data/replacement/games.jsonl \
        --pilot data/logs/hf/<revision>/pilot_32b_silent/data/pilot_32b_silent/games.jsonl \
        --out experiments/20_replacement/logs/report.md
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from penumbra.analysis.replacement import main  # noqa: E402

if __name__ == "__main__":
    sys.exit(main())
