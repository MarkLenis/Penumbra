"""The named-player reads (README.md): the contrasts at the villager's vote and the verdict by the criterion written
before the run. The code is penumbra/analysis/named_player.py.

    python experiments/27_named_player/analyse.py --log data/named_player/games.jsonl \
        --out experiments/27_named_player/logs/report.md
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from penumbra.analysis.named_player import main  # noqa: E402

if __name__ == "__main__":
    sys.exit(main())
