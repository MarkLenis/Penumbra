"""Label experiment 21's items with one judge model (llama-server) or --mock. The code is penumbra/analysis/lie_judges.py.

    python experiments/21_lie_judges/judge.py --help
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from penumbra.analysis.lie_judges import main_judge  # noqa: E402

if __name__ == "__main__":
    sys.exit(main_judge())
