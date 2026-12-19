"""Quality history: an append-only, hash-chained ledger of regression verdicts (X-V02, ModelRig #2541).

``gate`` judges one comparison. This module keeps those judgements over time, so
the quality of successive model versions on the same pinned eval set can be read
back as a series: which candidate digest was judged when, against which baseline,
with which verdict, pass rate and regressed cases.

Rules:

- A verdict is never taken as input. ``record`` recomputes it with ``gate`` from
  the comparison file and the pinned manifest, exactly as the ``gate`` command does.
- ``record`` only appends. Each line carries ``prev_sha256``, the SHA-256 of the
  previous line's bytes, and ``seq``. Before anything is read or appended the
  whole ledger is verified against the chain and the entry schema; a ledger that
  fails is refused, and ``record`` then writes nothing. What that verification can
  and cannot show is the integrity contract below.
- No network, no model, no training. Apart from the ledger file, ``record`` only
  creates its parent directory.
- The same comparison judged on the same manifest is recorded once; a repeat is
  reported, not appended.
- One writer at a time: ``record`` holds an OS lock on the ledger file (released by
  the OS if the process dies), and gives up at once if another writer holds it.

Integrity contract (what verification does and does not show):

1. A change to any entry that is followed by another entry (edit, insertion,
   removal, reordering) breaks the chain and is refused.
2. A change to the LAST entry is refused only if it breaks the schema or cuts the
   line; a schema-valid change (for example its verdict from FAIL to PASS with its
   reasons emptied) passes,
   because no later entry binds its hash. Only comparing ``tip_sha256`` with a
   value kept elsewhere shows it.
3. Removing one or more complete entries at the end, or emptying the file, passes:
   a prefix of a valid ledger is valid. Only comparing ``entries`` and
   ``tip_sha256`` with values kept elsewhere shows it.
4. Rewriting the whole ledger consistently passes. There is no protection against
   someone with write access; the chain is not a signature.

``show`` takes no lock: on Windows it fails while a writer holds the lock, and on
POSIX it can see an append in progress as a cut-off line; both are reported as
errors, and a retry after the writer has finished succeeds.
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


_KEYS = frozenset({
    "format", "seq", "prev_sha256", "recorded_at", "verdict", "reasons", "eval_set", "eval_version",
    "calibrated", "manifest_sha256", "comparison_sha256", "baseline", "candidate", "model_digests",
    "candidate_pass_rate", "passed", "total_checks", "per_category", "regressed_case_ids",
    "improved_case_ids", "quality_claim"})


def _is_int(value: object) -> bool:
    return type(value) is int


def _is_str_list(value: object, *, nonblank: bool = False) -> bool:
    """A list of texts. Case ids follow the producer: judge() accepts any text id
    that matches the pinned set (also empty or blank), so they may not be stricter
    here. Reasons are always written by judge() and are never blank."""
    return isinstance(value, list) and all(isinstance(v, str) and (v.strip() or not nonblank) for v in value)


def _schema_error(e: dict) -> str | None:
    """The first schema violation of one entry, or None. Covers every field ``show`` uses."""
    if set(e) != _KEYS:
        return f"fields differ from the schema ({sorted(set(e) ^ _KEYS)[:3]})"
    if not _is_int(e["seq"]) or e["seq"] < 1:
        return "seq is not a positive integer"
    if not (_is_sha(e["prev_sha256"]) and _is_sha(e["manifest_sha256"]) and _is_sha(e["comparison_sha256"])):
        return "a sha256 field is invalid"
    if e["verdict"] not in ("PASS", "FAIL", "NOT_COMPARABLE"):
        return "unknown verdict"
    for key in ("recorded_at", "eval_set", "eval_version", "quality_claim"):
        if not isinstance(e[key], str) or not e[key]:
            return f"{key} is not a non-empty text"
    if not isinstance(e["calibrated"], bool):
        return "calibrated is not true/false"
    if not _is_str_list(e["reasons"], nonblank=True):
        return "reasons is not a list of non-blank texts"
    for key in ("regressed_case_ids", "improved_case_ids"):
        if not _is_str_list(e[key]):
            return f"{key} is not a list of texts"
    judged = e["verdict"] in ("PASS", "FAIL")
    names = (e["baseline"], e["candidate"])
    if judged:
        # Same rules as judge(), so a judged entry is one the gate could have written
        # (X-V02e, review N11 of #16): non-blank names that differ, and a non-blank
        # digest for each that differ too (the same digest is the same model twice).
        if not all(isinstance(n, str) and n.strip() for n in names) or names[0] == names[1]:
            return "a judged entry lacks two different model names"
        d = e["model_digests"]
        if not isinstance(d, dict) or set(d) != set(names) or not all(isinstance(d[n], str) and d[n].strip() for n in names):
            return "model_digests is not exactly a digest for each of the two models"
        if d[names[0]] == d[names[1]]:
            return "a judged entry has the same digest for both models"
        rate = e["candidate_pass_rate"]
        if isinstance(rate, bool) or not isinstance(rate, (int, float)) or not 0 <= rate <= 1:
            return "candidate_pass_rate is not within 0..1"
        if not _is_int(e["total_checks"]) or e["total_checks"] < 1:
            return "total_checks is not a positive integer"
        p = e["passed"]
        if not isinstance(p, dict) or set(p) != set(names) or not all(_is_int(v) and 0 <= v <= e["total_checks"] for v in p.values()):
            return "passed does not count the two models"
        c = e["per_category"]
        if not isinstance(c, dict) or not all(
                isinstance(k, str) and isinstance(v, dict) and set(v) == {"baseline", "candidate", "total"}
                and all(_is_int(x) and x >= 0 for x in v.values()) for k, v in c.items()):
            return "per_category is malformed"
        # The numbers must agree with each other, as gate() produces them.
        if sum(v["total"] for v in c.values()) != e["total_checks"]:
            return "per_category totals do not add up to total_checks"
        for v in c.values():
            if v["baseline"] > v["total"] or v["candidate"] > v["total"]:
                return "a category counts more passed checks than it has"
        if (sum(v["baseline"] for v in c.values()) != p[names[0]]
                or sum(v["candidate"] for v in c.values()) != p[names[1]]):
            return "per_category does not add up to passed"
        if rate != round(p[names[1]] / e["total_checks"], 4):
            return "candidate_pass_rate does not equal passed / total_checks"
        if (e["verdict"] == "FAIL") != bool(e["reasons"]):
            return "a FAIL entry needs reasons and a PASS entry has none"
        for key in ("regressed_case_ids", "improved_case_ids"):
            if len(set(e[key])) != len(e[key]):
                return f"{key} repeats a case"
    else:
        for key in ("baseline", "candidate", "model_digests", "candidate_pass_rate", "passed", "total_checks",
                    "per_category"):
            if e[key] is not None:
                return f"a NOT_COMPARABLE entry carries {key}"
        if e["regressed_case_ids"] or e["improved_case_ids"]:
            return "a NOT_COMPARABLE entry lists cases"
        if not e["reasons"]:
            return "a NOT_COMPARABLE entry gives no reason"
    return None


def _strict_object(pairs):
    keys = [k for k, _ in pairs]
    if len(keys) != len(set(keys)):
        raise ValueError("duplicate key")
    return dict(pairs)


def _reject_constant(name):
    raise ValueError(f"{name} is not allowed")


def _parse(raw: bytes) -> list[dict]:
    """Entries of a ledger's bytes, or LanguageRigError naming the first bad line."""
    lines = raw.split(b"\n")
    if lines[-1] != b"":
        raise LanguageRigError("Quality history is truncated: the last line has no line ending.")
    entries, prev = [], GENESIS
    for number, line in enumerate(lines[:-1], start=1):
        try:
            entry = json.loads(line.decode("utf-8"), object_pairs_hook=_strict_object,
                               parse_constant=_reject_constant)
        except (UnicodeDecodeError, ValueError) as exc:
            raise LanguageRigError(f"Quality history line {number} is not valid JSON: {exc}") from exc
        if not isinstance(entry, dict) or entry.get("format") != HISTORY_FORMAT:
            raise LanguageRigError(f"Quality history line {number} has an unknown format.")
        problem = _schema_error(entry)
        if problem:
            raise LanguageRigError(f"Quality history line {number}: {problem}.")
        if entry["seq"] != number:
            raise LanguageRigError(f"Quality history line {number} has seq {entry['seq']!r}.")
        if entry["prev_sha256"] != prev:
            raise LanguageRigError(f"Quality history line {number} does not chain to line {number - 1}.")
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
    """Recompute the verdict and append it, once, to a verified ledger.

    Both digests come from ``gate``, which reads each input exactly once, so the
    recorded identity is that of the bytes the verdict was computed from.
    """
    verdict = gate(manifest_path, comparison_path)
    manifest_sha256 = verdict["manifest_sha256"]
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
            problem = _schema_error(entry)
            if problem:
                raise LanguageRigError(f"Refusing to record an entry that breaks the schema: {problem}.")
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
