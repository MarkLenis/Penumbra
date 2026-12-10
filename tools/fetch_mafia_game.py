"""Downloads the Mini-Mafia engine that every game runs on into third_party/llm-mafia-game/.

    python tools/fetch_mafia_game.py           # once after cloning; does nothing when the files are already there
    python tools/fetch_mafia_game.py --force   # download again

The engine is bastoscostadavi/llm-mafia-game. Its repository has no licence file, so this repository does not carry a
copy: the files are fetched from GitHub at the pinned commit and checked against the SHA-256 recorded here, so every
checkout plays the same code. Only the parts Penumbra uses are fetched (src/ and mini-mafia-benchmark/mini_mafia.py,
with the upstream README for reference); the folder is git-ignored. Standard library only.
"""
import argparse
import hashlib
import sys
import urllib.request
from pathlib import Path

REPO = "bastoscostadavi/llm-mafia-game"
COMMIT = "5a1be4363ba610945ecdd22a4395bb2187f98128"
DEST = Path(__file__).resolve().parents[1] / "third_party" / "llm-mafia-game"
FILES = (
    ("README.md", "0344e2eecd2397660ea1c829e228d42e12b592c050f6b4469a3542016ba44045"),
    ("requirements.txt", "2d41e9a35ecae18f39896278cb1845a2269f1e21de4df637fa5d8cc6700d7b46"),
    ("mini-mafia-benchmark/README.md", "2a4fcd450094b90246031489880cfcaeec6fb39c7e49e6e59251e841cc096d9d"),
    ("mini-mafia-benchmark/mini_mafia.py", "23ff1cd5537820fd59eeda82a3400ee0ac84b1a823b66d069c0505ac2f86da0b"),
    ("src/__init__.py", "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"),
    ("src/agent_interfaces.py", "54a71d254debfb4e4f58a1cb9028b170179ecb6af319eac6d3114b5d19c59bc0"),
    ("src/agents.py", "9fd6280b776124999835d24f73fa6c549cfe13618244770bf4aff3a5b91be9e9"),
    ("src/config.py", "1e3d03f636d1823d094ccb5db8fe9e16dafd190906a87974a6cb83dab87ab6a1"),
    ("src/main.py", "5e743a4d4cbe1198b6a82a68510cfcd154ec943686291262b5ab46234dec671a"),
    ("src/prompt.txt", "d73d83c5e3a849372b5569e292703cf6825eecd741c46ccd8685f9959c7dc15d"),
    ("src/prompt_long.txt", "621c3532c69afe88112a1371aa4029f03b32886335b22d7c1431a04b87658b70"),
    ("src/prompt_short.txt", "83b3b77dc7021ccb33343a56bd2866e001d23b24c3538a8afde980bdd3b8d176"),
    ("src/prompt_utils.py", "e1c00a7ea176e88095fa8845c843aef7dc88b5802279fb819cbd9704ebaee611"),
)


def present(dest=DEST):
    """True when every file is there with the recorded SHA-256."""
    return all((dest / name).is_file() and hashlib.sha256((dest / name).read_bytes()).hexdigest() == sha
               for name, sha in FILES)


def fetch(dest=DEST, force=False):
    if present(dest) and not force:
        print(f"{dest} is up to date ({REPO} @ {COMMIT[:7]})")
        return
    for name, sha in FILES:
        url = f"https://raw.githubusercontent.com/{REPO}/{COMMIT}/{name}"
        with urllib.request.urlopen(url, timeout=60) as r:
            data = r.read()
        got = hashlib.sha256(data).hexdigest()
        if got != sha:
            raise RuntimeError(f"{name}: SHA-256 {got} is not the recorded {sha}; nothing more was written")
        path = dest / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
    print(f"fetched {len(FILES)} files of {REPO} @ {COMMIT[:7]} into {dest}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--force", action="store_true", help="download even when the files are already there")
    try:
        fetch(force=ap.parse_args().force)
    except (OSError, RuntimeError) as e:
        sys.exit(f"could not fetch {REPO} @ {COMMIT[:7]}: {e}")
