"""Operator-only local CLI for a pre-existing private registry."""

import argparse
import json
from pathlib import Path

from resumeanalysis.config import Settings
from resumeanalysis.registry import download, latest, publish


def main():
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="command", required=True)
    resolve = sub.add_parser("latest")
    resolve.add_argument("--training", action="store_true")
    fetch = sub.add_parser("verify")
    fetch.add_argument("commit")
    push = sub.add_parser("publish")
    push.add_argument("directory", type=Path)
    push.add_argument("review", type=Path)
    push.add_argument("limits", type=Path)
    push.add_argument("--production", action="store_true")
    a = p.parse_args()
    s = Settings.from_env()
    if a.command == "latest":
        print(latest(s.adapter_repo, approved=not a.training))
    elif a.command == "verify":
        print(download(s.adapter_repo, a.commit, s.gemma_model, s.gemma_revision))
    else:
        print(
            publish(
                a.directory,
                s.adapter_repo,
                s.gemma_model,
                s.gemma_revision,
                json.loads(a.review.read_text()),
                json.loads(a.limits.read_text()),
                production=a.production,
            )
        )


if __name__ == "__main__":
    main()
