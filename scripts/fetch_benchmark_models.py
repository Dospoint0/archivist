#!/usr/bin/env python3
"""Print or execute an exact, budgeted repo-only model acquisition plan."""

import argparse
import sys
from pathlib import Path

from pydantic import TypeAdapter, ValidationError

from archivist.catalog import Artifact
from archivist.runtime import (
    DownloadConsent,
    ModelSetupError,
    download_models,
    plan_downloads,
    resolve_model_store,
    verify_model_files,
)

ROOT = Path(__file__).resolve().parents[1]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path, help="JSON array of pinned Artifact records")
    parser.add_argument("--purpose", required=True, help="one-line download ledger explanation")
    parser.add_argument("--yes", action="store_true", help="approve the exact printed plan")
    args = parser.parse_args()
    try:
        manifest = args.manifest.resolve(strict=True)
        if not manifest.is_relative_to(ROOT):
            parser.error("manifest must be inside the Archivist repository")
        artifacts = TypeAdapter(tuple[Artifact, ...]).validate_json(manifest.read_bytes())
        if not artifacts:
            parser.error("manifest must list at least one artifact")
        store = resolve_model_store(ROOT, dev_repo_root=ROOT)
        plan = plan_downloads(store, artifacts, purpose=args.purpose)
        print(f"Destination: {store.root}")
        for file in plan.files:
            print(f"  {file.path}: {file.size_bytes:,} bytes — {file.url}")
        print(f"Transfer total: {plan.total_bytes:,} bytes", flush=True)
        if plan.files and not args.yes:
            print("Plan only; rerun with --yes to authorize this acquisition.")
            return 0
        download_models(plan, DownloadConsent(plan=plan, approved=args.yes))
        files = verify_model_files(store, artifacts)
        print(f"Verified {len(files)} benchmark artifacts. No release evidence added.")
        return 0
    except (ModelSetupError, OSError, ValidationError, ValueError) as exc:
        print(f"Model acquisition stopped: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
