"""Reproduce the versioned source adapter from Git without installing the historical service."""

import argparse
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

REVISION = "799787f288ce78565a18e12b84e62b9ea13a5f2a"


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("raw", type=Path)
    p.add_argument("destination", type=Path)
    p.add_argument("--download", action="store_true")
    args = p.parse_args()
    if args.download and args.raw.exists() and any(args.raw.iterdir()):
        raise ValueError("Download into a new raw directory or use the existing snapshot offline")
    if args.destination.exists():
        raise ValueError("Choose a new split directory")
    root = Path(__file__).resolve().parents[1]
    with tempfile.TemporaryDirectory() as temporary:
        history = Path(temporary)
        tree = history / "source.tar"
        subprocess.run(
            ["git", "archive", "-o", str(tree), REVISION, "src", "legacy/src"], cwd=root, check=True
        )
        subprocess.run(["tar", "-xf", str(tree), "-C", str(history)], check=True)
        env = dict(
            os.environ, PYTHONPATH=os.pathsep.join(str(history / d) for d in ("legacy/src", "src"))
        )
        subprocess.run(
            [
                sys.executable,
                "-c",
                """import sys
from resumeanalysis_legacy.data.download import download_candidates
from resumeanalysis_legacy.data.prepare import prepare_candidates
if sys.argv[3]=='1':
    download_candidates(sys.argv[1])
prepare_candidates(sys.argv[1],sys.argv[2])
""",
                str(args.raw.resolve()),
                str(args.destination.resolve()),
                str(int(args.download)),
            ],
            cwd=history,
            env=env,
            check=True,
        )
    print(json.loads((args.destination / "manifest.json").read_text())["splits"])


if __name__ == "__main__":
    main()
