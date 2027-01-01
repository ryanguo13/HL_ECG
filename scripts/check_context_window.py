#!/usr/bin/env python3
"""Measure live context-window occupancy for the active Codex main conversation.

Zero third-party dependencies (Python 3 standard library only).
Live occupancy is computed as:
    last_token_usage.total_tokens / model_context_window * 100.0
NOT cumulative total_token_usage across all turns.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from typing import Any


DEFAULT_REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_SESSIONS_DIR = Path.home() / ".codex" / "sessions"
MAX_SCAN_FILES = 60
TAIL_CHUNK_BYTES = 262_144  # 256 KiB


def _norm_path(raw: str | os.PathLike[str] | None) -> str:
    if not raw:
        return ""
    s = str(raw).strip()
    if s.startswith("\\\\?\\UNC\\"):
        s = "\\\\" + s[8:]
    elif s.startswith("\\\\?\\"):
        s = s[4:]
    return os.path.normcase(os.path.normpath(s))


def _read_first_session_meta(path: Path) -> dict[str, Any] | None:
    """Read the first session_meta line from a rollout JSONL file.

    Only the first session_meta accurately identifies whether this rollout
    file itself is a top-level main conversation (parent_thread_id is None)
    or a spawned subagent (parent_thread_id is set).
    """
    try:
        with path.open("r", encoding="utf-8", errors="replace") as fp:
            for idx, line in enumerate(fp):
                if idx > 20:
                    break
                if '"session_meta"' not in line:
                    continue
                try:
                    obj = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if obj.get("type") == "session_meta" and isinstance(obj.get("payload"), dict):
                    return obj["payload"]
    except OSError:
        return None
    return None


def _extract_last_token_count_from_text(text: str) -> dict[str, Any] | None:
    last_info: dict[str, Any] | None = None
    for line in reversed(text.splitlines()):
        if '"token_count"' not in line:
            continue
        try:
            obj = json.loads(line)
        except json.JSONDecodeError:
            continue
        if obj.get("type") != "event_msg":
            continue
        payload = obj.get("payload")
        if not isinstance(payload, dict) or payload.get("type") != "token_count":
            continue
        info = payload.get("info")
        if isinstance(info, dict) and isinstance(info.get("last_token_usage"), dict):
            last_info = info
            break
    return last_info


def _read_last_token_count(path: Path) -> dict[str, Any] | None:
    try:
        size = path.stat().st_size
    except OSError:
        return None

    # Expand tail read progressively for fast execution on multi-MB rollout logs.
    read_sizes = [TAIL_CHUNK_BYTES, 1_048_576, 4_194_304, size]
    seen_full = False
    for chunk_size in read_sizes:
        if chunk_size >= size:
            if seen_full:
                break
            offset = 0
            seen_full = True
        else:
            offset = size - chunk_size
        try:
            with path.open("rb") as fp:
                fp.seek(offset)
                raw = fp.read()
        except OSError:
            return None
        if offset > 0:
            nl = raw.find(b"\n")
            if nl != -1:
                raw = raw[nl + 1 :]
        text = raw.decode("utf-8", errors="replace")
        info = _extract_last_token_count_from_text(text)
        if info is not None:
            return info
    return None


def _discover_rollout_file(
    sessions_dir: Path,
    target_cwd: str,
    session_id: str | None,
) -> tuple[Path | None, dict[str, Any] | None]:
    if not sessions_dir.exists():
        return None, None

    try:
        candidates = sorted(
            sessions_dir.rglob("rollout-*.jsonl"),
            key=lambda p: p.stat().st_mtime,
            reverse=True,
        )[:MAX_SCAN_FILES]
    except OSError:
        return None, None

    norm_cwd = _norm_path(target_cwd)
    target_sid = session_id.strip() if session_id else None

    for path in candidates:
        meta = _read_first_session_meta(path)
        if meta is None:
            continue
        meta_id = str(meta.get("id") or meta.get("session_id") or "")
        if target_sid:
            if meta_id == target_sid or path.stem.endswith(target_sid):
                return path, meta
            continue

        parent_id = meta.get("parent_thread_id")
        if parent_id is not None:
            continue
        meta_cwd = _norm_path(meta.get("cwd"))
        if meta_cwd and meta_cwd == norm_cwd:
            return path, meta

    return None, None


def _build_report(
    rollout_file: Path | None,
    meta: dict[str, Any] | None,
    info: dict[str, Any] | None,
    low_pct: float,
    high_pct: float,
    target_cwd: str,
    requested_session_id: str | None,
) -> dict[str, Any]:
    threshold_band = f"{low_pct:.1f}% - {high_pct:.1f}%"
    base: dict[str, Any] = {
        "session_id": None,
        "cwd": str(target_cwd),
        "requested_session_id": requested_session_id,
        "rollout_file": str(rollout_file) if rollout_file else None,
        "used_tokens": None,
        "context_window": None,
        "usage_pct": None,
        "cumulative_total_tokens": None,
        "threshold_band": threshold_band,
        "low_pct": low_pct,
        "high_pct": high_pct,
        "tokens_until_70pct": None,
        "state": "NO_ACTIVE_SESSION_YET",
        "handoff_required": False,
    }

    if rollout_file is None or meta is None:
        return base

    base["session_id"] = meta.get("id") or meta.get("session_id")
    if info is None:
        return base

    last_usage = info.get("last_token_usage") or {}
    used_tokens = last_usage.get("total_tokens")
    if used_tokens is None:
        in_tok = last_usage.get("input_tokens")
        out_tok = last_usage.get("output_tokens")
        if isinstance(in_tok, (int, float)) or isinstance(out_tok, (int, float)):
            used_tokens = int(in_tok or 0) + int(out_tok or 0)

    context_window = info.get("model_context_window") or meta.get("context_window")
    total_usage = info.get("total_token_usage") or {}
    cumulative_total = total_usage.get("total_tokens")

    if not isinstance(used_tokens, (int, float)) or not isinstance(context_window, (int, float)) or context_window <= 0:
        return base

    used_int = int(used_tokens)
    window_int = int(context_window)
    usage_pct = round(100.0 * used_int / window_int, 2)
    low_tokens = int(window_int * (low_pct / 100.0))
    tokens_until_low = max(0, low_tokens - used_int)

    if usage_pct < low_pct:
        state = "CONTINUE"
        handoff_required = False
    elif usage_pct <= high_pct:
        state = "HANDOFF_NOW"
        handoff_required = True
    else:
        state = "HANDOFF_URGENT"
        handoff_required = True

    base.update(
        {
            "used_tokens": used_int,
            "context_window": window_int,
            "usage_pct": usage_pct,
            "cumulative_total_tokens": int(cumulative_total) if isinstance(cumulative_total, (int, float)) else None,
            "tokens_until_70pct": tokens_until_low,
            "state": state,
            "handoff_required": handoff_required,
        }
    )
    return base


def _print_human(report: dict[str, Any]) -> None:
    print(f"STATE={report['state']} | handoff_required={report['handoff_required']}")
    print(f"threshold_band: {report['threshold_band']}")
    print(f"session_id: {report['session_id']}")
    print(f"rollout_file: {report['rollout_file']}")
    if report["used_tokens"] is not None and report["context_window"] is not None:
        print(
            f"context_usage: {report['used_tokens']:,} / {report['context_window']:,} tokens "
            f"({report['usage_pct']:.2f}%)"
        )
        print(f"tokens_until_70pct: {report['tokens_until_70pct']:,}")
        if report["cumulative_total_tokens"] is not None:
            print(f"cumulative_total_tokens (info only): {report['cumulative_total_tokens']:,}")
    else:
        print("context_usage: unavailable (no matching session token_count yet)")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Check live context-window usage for the active Codex main session."
    )
    parser.add_argument(
        "--cwd",
        default=str(DEFAULT_REPO_ROOT),
        help="Workspace directory to match against session_meta.cwd (default: repo root).",
    )
    parser.add_argument(
        "--session-id",
        default=os.environ.get("CODEX_THREAD_ID") or None,
        help="Explicit Codex session/thread ID (default: $CODEX_THREAD_ID).",
    )
    parser.add_argument(
        "--file",
        default=None,
        help="Explicit rollout-*.jsonl path for deterministic testing.",
    )
    parser.add_argument(
        "--sessions-dir",
        default=str(DEFAULT_SESSIONS_DIR),
        help="Codex sessions root directory (default: ~/.codex/sessions).",
    )
    parser.add_argument(
        "--low",
        type=float,
        default=70.0,
        help="Lower handoff trigger percentage (default: 70.0).",
    )
    parser.add_argument(
        "--high",
        type=float,
        default=80.0,
        help="Urgent handoff upper threshold percentage (default: 80.0).",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Emit machine-readable JSON output.",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if args.file:
        rollout_file = Path(args.file)
        if not rollout_file.is_file():
            report = _build_report(
                rollout_file=None,
                meta=None,
                info=None,
                low_pct=args.low,
                high_pct=args.high,
                target_cwd=args.cwd,
                requested_session_id=args.session_id,
            )
            report["error"] = f"Rollout file not found: {rollout_file}"
        else:
            meta = _read_first_session_meta(rollout_file) or {}
            info = _read_last_token_count(rollout_file)
            report = _build_report(
                rollout_file=rollout_file,
                meta=meta,
                info=info,
                low_pct=args.low,
                high_pct=args.high,
                target_cwd=str(meta.get("cwd") or args.cwd),
                requested_session_id=args.session_id,
            )
    else:
        rollout_file, meta = _discover_rollout_file(
            sessions_dir=Path(args.sessions_dir),
            target_cwd=args.cwd,
            session_id=args.session_id,
        )
        info = _read_last_token_count(rollout_file) if rollout_file else None
        report = _build_report(
            rollout_file=rollout_file,
            meta=meta,
            info=info,
            low_pct=args.low,
            high_pct=args.high,
            target_cwd=args.cwd,
            requested_session_id=args.session_id,
        )

    if args.json:
        print(json.dumps(report, ensure_ascii=False, indent=2))
    else:
        _print_human(report)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
