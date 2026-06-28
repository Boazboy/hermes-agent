#!/usr/bin/env python3
"""Create or update an Obsidian engineering note for a Hermes code change.

This script is intentionally filesystem-only and safe by default. It creates a
searchable markdown record that captures the problem, root cause, files changed,
fix rationale, tests, and follow-up work for significant engineering changes.

Usage:
  python scripts/create_engineering_note.py \
    --title "Hermes profile shows session model override" \
    --problem "After /model ariel:latest, /profile still showed GPT-OSS 20B." \
    --root-cause "/profile read model.default through _resolve_gateway_model instead of session overrides." \
    --files "gateway/run.py" "tests/gateway/test_session_info.py" \
    --tests "python -m pytest tests/gateway/test_session_info.py -q -o 'addopts='" \
    --follow-up "Restart gateway and verify /model then /profile from Telegram."
"""

from __future__ import annotations

import argparse
import os
import re
import subprocess
from datetime import datetime
from pathlib import Path


def _vault_path() -> Path:
    raw = os.environ.get("OBSIDIAN_VAULT_PATH", "").strip()
    if raw:
        return Path(raw).expanduser()

    env_file = Path.home() / ".hermes" / ".env"
    if env_file.exists():
        for line in env_file.read_text(errors="ignore").splitlines():
            if line.strip().startswith("OBSIDIAN_VAULT_PATH="):
                value = line.split("=", 1)[1].strip().strip('"').strip("'")
                if value:
                    return Path(value).expanduser()

    return Path.home() / "Documents" / "Obsidian Vault"


def _slug(title: str) -> str:
    slug = re.sub(r"[^A-Za-z0-9]+", "-", title).strip("-").lower()
    return slug or "engineering-note"


def _git(command: list[str]) -> str:
    try:
        return subprocess.check_output(command, text=True, stderr=subprocess.STDOUT).strip()
    except Exception:
        return ""


def _bullet(items: list[str]) -> str:
    if not items:
        return "- None recorded."
    return "\n".join(f"- {item}" for item in items)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--title", required=True)
    parser.add_argument("--problem", required=True)
    parser.add_argument("--root-cause", required=True)
    parser.add_argument("--reasoning", default="")
    parser.add_argument("--files", nargs="*", default=[])
    parser.add_argument("--tests", nargs="*", default=[])
    parser.add_argument("--follow-up", nargs="*", default=[])
    parser.add_argument("--note-dir", default="Engineering/Hermes")
    parser.add_argument("--repo", default=os.getcwd())
    args = parser.parse_args()

    vault = _vault_path()
    if not vault.exists():
        raise SystemExit(f"Obsidian vault not found: {vault}")

    repo = Path(args.repo).resolve()
    branch = _git(["git", "-C", str(repo), "branch", "--show-current"])
    commit = _git(["git", "-C", str(repo), "rev-parse", "--short", "HEAD"])
    status = _git(["git", "-C", str(repo), "status", "--short"])

    date = datetime.now().strftime("%Y-%m-%d")
    note_dir = vault / args.note_dir
    note_dir.mkdir(parents=True, exist_ok=True)
    note_path = note_dir / f"{date} - {_slug(args.title)}.md"

    default_reasoning = (
        "The fix aligns the status/reporting path with the runtime path so "
        "diagnostics reflect the effective behavior users experience."
    )
    content = "\n".join([
        f"# {args.title}",
        "",
        f"Date: {date}",
        "Project: Hermes Agent",
        f"Repository: `{repo}`",
        f"Branch: `{branch or 'unknown'}`",
        f"Base commit when documented: `{commit or 'unknown'}`",
        "Tags: #Hermes #EngineeringLog #BugFix",
        "",
        "## Problem / Symptom",
        "",
        args.problem,
        "",
        "## Root Cause",
        "",
        args.root_cause,
        "",
        "## Files Changed",
        "",
        _bullet(args.files),
        "",
        "## Reasoning Behind the Fix",
        "",
        args.reasoning or default_reasoning,
        "",
        "## Tests / Verification",
        "",
        _bullet(args.tests),
        "",
        "## Reusable Functionality / Tooling",
        "",
        "- Added/used `scripts/create_engineering_note.py` as a reusable helper for creating permanent Obsidian engineering notes for significant Hermes fixes.",
        "- Future significant fixes should run this script or update the corresponding note before commit.",
        "",
        "## Follow-up Work",
        "",
        _bullet(args.follow_up),
        "",
        "## Git Working Tree Snapshot When Note Was Written",
        "",
        "```text",
        status or "clean",
        "```",
        "",
    ])

    if note_path.exists():
        note_path.write_text(note_path.read_text() + "\n---\n\n" + content)
    else:
        note_path.write_text(content)

    print(note_path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
