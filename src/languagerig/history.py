"""Quality history: an append-only, hash-chained ledger of regression verdicts (X-V02, ModelRig #2541).

``gate`` judges one comparison. This module keeps those judgements over time, so
the quality of successive model versions on the same pinned eval set can be read
back as a series: which candidate digest was judged when, against which baseline,
with which verdict, pass rate and regressed cases.

Rules:

- A verdict is never taken as input. ``record`` recomputes it with ``gate`` from
  the comparison file and the pinned manifest, exactly as the ``gate`` command does.
- The ledger only grows. Each line carries ``prev_sha256``, the SHA-256 of the
  previous line's bytes, and ``seq``. Before anything is read or appended the whole
  chain is verified; a broken, reordered or truncated ledger is refused, and
  ``record`` then writes nothing.
- The same comparison judged on the same manifest is recorded once; a repeat is
  reported, not appended.
- One writer at a time: ``record`` holds an OS lock on the ledger file (released by
  the OS if the process dies), and gives up at once if another writer holds it.
- No network, no model, no training, nothing outside the ledger file is written.

The chain detects accidental or uncoordinated edits of any line but the last; the
last line is covered by comparing ``tip_sha256`` with a value kept elsewhere. It is
no protection against someone with write access who rewrites the whole file.
Like the gate, the history makes no quality claim beyond the automatic checks.
"""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path

from .core import LanguageRigError, now
from .gate import gate

HISTORY_FORMAT = "languagerig-quality-history/v1"
GENESIS = "0" * 64
_SHA_HEX = frozenset("0123456789abcdef")


def default_ledger(workspace: Path) -> Path:
    return workspace / "eval" / "quality-history.jsonl"


def _is_sha(value: object) -> bool:
    return isinstance(value, str) and len(value) == 64 and set(value) <= _SHA_HEX


def _parse(raw: bytes) -> list[dict]:
    """Entries of a ledger's bytes, or LanguageRigError naming the first bad line."""
    if not raw:
        return []
    if not raw.endswith(b"\n"):
        raise LanguageRigError("Quality history is truncated: the last line has no line ending.")
    entries, prev = [], GENESIS
    for number, line in enumerate(raw[:-1].split(b"\n"), start=1):
        try:
            entry = json.loads(line.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise LanguageRigError(f"Quality history line {number} is not JSON: {exc}") from exc
        if not isinstance(entry, dict) or entry.get("format") != HISTORY_FORMAT:
            raise LanguageRigError(f"Quality history line {number} has an unknown format.")
        if entry.get("seq") != number or isinstance(entry.get("seq"), bool):
            raise LanguageRigError(f"Quality history line {number} has seq {entry.get('seq')!r}.")
        if entry.get("prev_sha256") != prev:
            raise LanguageRigError(f"Quality history line {number} does not chain to line {number - 1}.")
        for key in ("comparison_sha256", "manifest_sha256"):
            if not _is_sha(entry.get(key)):
                raise LanguageRigError(f"Quality history line {number} lacks a valid {key}.")
        if entry.get("verdict") not in ("PASS", "FAIL", "NOT_COMPARABLE"):
            raise LanguageRigError(f"Quality history line {number} has an unknown verdict.")
        entries.append(entry)
        prev = hashlib.sha256(line + b"\n").hexdigest()
    return entries


def _tip(raw: bytes) -> str:
    if not raw:
        return GENESIS
    last = raw[:-1].rsplit(b"\n", 1)[-1]
    return hashlib.sha256(last + b"\n").hexdigest()


def _lock(stream) -> None:
    try:
        if os.name == "nt":
            import msvcrt
            stream.seek(0)
            msvcrt.locking(stream.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl
            fcntl.flock(stream.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError as exc:
        raise LanguageRigError("Quality history is being written by another process; nothing recorded.") from exc


def _unlock(stream) -> None:
    if os.name == "nt":
        import msvcrt
        stream.seek(0)
        msvcrt.locking(stream.fileno(), msvcrt.LK_UNLCK, 1)
    else:
        import fcntl
        fcntl.flock(stream.fileno(), fcntl.LOCK_UN)


def _entry(verdict: dict, *, seq: int, prev: str, manifest_sha256: str) -> dict:
    return {
        "format": HISTORY_FORMAT,
        "seq": seq,
        "prev_sha256": prev,
        "recorded_at": now(),
        "verdict": verdict["verdict"],
        "reasons": verdict.get("reasons", []),
        "eval_set": verdict["eval_set"],
        "eval_version": verdict["eval_version"],
        "calibrated": verdict["calibrated"],
        "manifest_sha256": manifest_sha256,
        "comparison_sha256": verdict["comparison_sha256"],
        "baseline": verdict.get("baseline"),
        "candidate": verdict.get("candidate"),
        "model_digests": verdict.get("model_digests"),
        "candidate_pass_rate": verdict.get("candidate_pass_rate"),
        "passed": verdict.get("passed"),
        "total_checks": verdict.get("total_checks"),
        "per_category": verdict.get("per_category"),
        "regressed_case_ids": [r["id"] for r in verdict.get("regressed_cases", [])],
        "improved_case_ids": [r["id"] for r in verdict.get("improved_cases", [])],
        "quality_claim": verdict["quality_claim"],
    }


def record(manifest_path: Path, comparison_path: Path, ledger: Path) -> dict:
    """Recompute the verdict and append it, once, to a verified ledger."""
    verdict = gate(manifest_path, comparison_path)
    manifest_sha256 = hashlib.sha256(manifest_path.read_bytes()).hexdigest()
    ledger.parent.mkdir(parents=True, exist_ok=True)
    with ledger.open("ab+") as stream:
        _lock(stream)
        try:
            stream.seek(0)
            raw = stream.read()
            entries = _parse(raw)
            for entry in entries:
                if (entry["comparison_sha256"] == verdict["comparison_sha256"]
                        and entry["manifest_sha256"] == manifest_sha256):
                    return {"ledger": str(ledger), "recorded": False, "already_recorded_seq": entry["seq"],
                            "entries": len(entries), "tip_sha256": _tip(raw)}
            entry = _entry(verdict, seq=len(entries) + 1, prev=_tip(raw), manifest_sha256=manifest_sha256)
            line = json.dumps(entry, ensure_ascii=False, sort_keys=True, separators=(",", ":"),
                              allow_nan=False).encode("utf-8") + b"\n"
            stream.seek(0, os.SEEK_END)
            stream.write(line)
            stream.flush()
            os.fsync(stream.fileno())
        finally:
            _unlock(stream)
    return {"ledger": str(ledger), "recorded": True, "entry": entry, "entries": entry["seq"],
            "tip_sha256": hashlib.sha256(line).hexdigest()}


def show(ledger: Path) -> dict:
    """The verified series, oldest first. Refuses a broken ledger."""
    try:
        raw = ledger.read_bytes()
    except FileNotFoundError:
        raw = b""
    entries = _parse(raw)
    rows = []
    for e in entries:
        digests = e.get("model_digests") or {}
        candidate = e.get("candidate")
        rows.append({
            "seq": e["seq"], "recorded_at": e.get("recorded_at"),
            "eval": f"{e.get('eval_set')}@{e.get('eval_version')}", "verdict": e["verdict"],
            "candidate": candidate, "candidate_digest": (digests.get(candidate) or "")[:12] or None,
            "baseline": e.get("baseline"), "candidate_pass_rate": e.get("candidate_pass_rate"),
            "regressions": len(e.get("regressed_case_ids") or []), "calibrated": e.get("calibrated"),
        })
    return {"ledger": str(ledger), "chain": "intact", "entries": len(entries), "tip_sha256": _tip(raw),
            "rows": rows, "quality_claim": "none: automatic checks only; free-form cases need human review"}
