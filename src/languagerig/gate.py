"""Regression gate for a versioned Danish evaluation set (G09, ModelRig #2541).

``evaluate`` records what two models answered. This module decides, from that
record alone and without a model, whether the candidate regressed against the
baseline on the automatic checks of one pinned, versioned case set.

The verdict is one of:

- ``PASS``: no regression beyond the manifest's limits;
- ``FAIL``: a regression beyond them, with every regressed case named;
- ``NOT_COMPARABLE``: the comparison is not of this case set (other bytes),
  did not complete, or does not carry what the gate needs.

The gate is about the deterministic checks only. It never claims better
Danish: free-form cases stay for human review, and the manifest says whether
its thresholds are calibrated. Until a baseline has been measured on the rig
they are not, and the verdict says so.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

from .core import LanguageRigError, file_digest

MANIFEST_FORMAT = "languagerig-eval-set/v1"
VERDICT_FORMAT = "languagerig-regression-verdict/v1"


def load_manifest(path: Path) -> dict:
    try:
        manifest = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise LanguageRigError(f"Cannot read eval-set manifest: {exc}") from exc
    if not isinstance(manifest, dict) or manifest.get("format") != MANIFEST_FORMAT:
        raise LanguageRigError("Unknown eval-set manifest format.")
    for key in ("name", "version", "cases_file", "cases_sha256"):
        if not isinstance(manifest.get(key), str) or not manifest[key]:
            raise LanguageRigError(f"Eval-set manifest lacks {key}.")
    limits = manifest.get("thresholds")
    if not isinstance(limits, dict):
        raise LanguageRigError("Eval-set manifest lacks thresholds.")
    for key in ("max_total_regressions", "max_category_regressions"):
        value = limits.get(key)
        if isinstance(value, bool) or not isinstance(value, int) or value < 0:
            raise LanguageRigError(f"Threshold {key} must be a non-negative integer.")
    floor = limits.get("min_candidate_pass_rate")
    if floor is not None and (isinstance(floor, bool) or not isinstance(floor, (int, float)) or not 0 <= floor <= 1):
        raise LanguageRigError("Threshold min_candidate_pass_rate must be null or within 0..1.")
    if not isinstance(limits.get("calibrated"), bool):
        raise LanguageRigError("Thresholds must say whether they are calibrated.")
    return manifest


def verify_cases(manifest: dict, manifest_path: Path) -> Path:
    """The case file the manifest pins, with the bytes it pins."""
    cases = (manifest_path.parent / manifest["cases_file"]).resolve()
    if not cases.is_file():
        raise LanguageRigError(f"Pinned case file is missing: {manifest['cases_file']}")
    if file_digest(cases) != manifest["cases_sha256"]:
        raise LanguageRigError("Case file bytes differ from the manifest; bump the eval-set version.")
    return cases


def _checks(row: dict, model: str) -> list[bool] | None:
    entry = row.get("models", {}).get(model)
    if not isinstance(entry, dict) or not isinstance(entry.get("checks"), list):
        return None
    out = []
    for check in entry["checks"]:
        if not isinstance(check, dict) or not isinstance(check.get("passed"), bool):
            return None
        out.append(check["passed"])
    return out


def judge(comparison: dict, manifest: dict) -> dict:
    """A verdict from a completed comparison and the pinned manifest. Pure."""
    verdict = {"format": VERDICT_FORMAT, "eval_set": manifest["name"], "eval_version": manifest["version"],
               "calibrated": manifest["thresholds"]["calibrated"], "thresholds": manifest["thresholds"],
               "quality_claim": "none: automatic checks only; free-form cases need human review"}

    def not_comparable(reason: str) -> dict:
        return {**verdict, "verdict": "NOT_COMPARABLE", "reasons": [reason]}

    if not isinstance(comparison, dict) or comparison.get("format") != "languagerig-comparison/v1":
        return not_comparable("not a languagerig comparison")
    if comparison.get("status") != "completed":
        return not_comparable(f"comparison status is {comparison.get('status')!r}, not 'completed'")
    if comparison.get("cases_sha256") != manifest["cases_sha256"]:
        return not_comparable("comparison was run on other case bytes than this eval-set version")
    baseline, candidate = comparison.get("baseline"), comparison.get("candidate")
    if not isinstance(baseline, str) or not isinstance(candidate, str) or baseline == candidate:
        return not_comparable("comparison does not name two different models")
    rows = comparison.get("results")
    if not isinstance(rows, list) or not rows:
        return not_comparable("comparison has no results")

    totals = {baseline: [0, 0], candidate: [0, 0]}
    per_category: dict[str, dict[str, int]] = {}
    regressed, improved = [], []
    for row in rows:
        b, c = _checks(row, baseline), _checks(row, candidate)
        if b is None or c is None or len(b) != len(c):
            return not_comparable(f"case {row.get('id')!r} lacks comparable check results")
        cat = row.get("category") if isinstance(row.get("category"), str) else "unspecified"
        bucket = per_category.setdefault(cat, {"baseline": 0, "candidate": 0, "total": 0})
        for name, values in ((baseline, b), (candidate, c)):
            totals[name][0] += sum(values)
            totals[name][1] += len(values)
        bucket["baseline"] += sum(b)
        bucket["candidate"] += sum(c)
        bucket["total"] += len(b)
        lost = sum(1 for x, y in zip(b, c) if x and not y)
        won = sum(1 for x, y in zip(b, c) if y and not x)
        if lost:
            regressed.append({"id": row.get("id"), "category": cat, "checks_lost": lost})
        if won:
            improved.append({"id": row.get("id"), "category": cat, "checks_won": won})

    total = totals[candidate][1]
    if total == 0:
        return not_comparable("no automatic checks to judge")
    limits = manifest["thresholds"]
    reasons = []
    lost_total = sum(r["checks_lost"] for r in regressed)
    if lost_total > limits["max_total_regressions"]:
        reasons.append(f"{lost_total} check(s) passed by the baseline fail on the candidate "
                       f"(limit {limits['max_total_regressions']})")
    for cat, bucket in sorted(per_category.items()):
        lost_cat = sum(r["checks_lost"] for r in regressed if r["category"] == cat)
        if lost_cat > limits["max_category_regressions"]:
            reasons.append(f"category {cat}: {lost_cat} regressed check(s) "
                           f"(limit {limits['max_category_regressions']})")
    rate = totals[candidate][0] / total
    floor = limits.get("min_candidate_pass_rate")
    if floor is not None and rate < floor:
        reasons.append(f"candidate pass rate {rate:.3f} is below the floor {floor}")
    return {**verdict, "verdict": "FAIL" if reasons else "PASS", "reasons": reasons,
            "baseline": baseline, "candidate": candidate,
            "model_digests": comparison.get("model_digests"),
            "passed": {baseline: totals[baseline][0], candidate: totals[candidate][0]}, "total_checks": total,
            "candidate_pass_rate": round(rate, 4), "per_category": per_category,
            "regressed_cases": regressed, "improved_cases": improved}


def gate(manifest_path: Path, comparison_path: Path) -> dict:
    manifest = load_manifest(manifest_path)
    verify_cases(manifest, manifest_path)
    try:
        comparison = json.loads(comparison_path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise LanguageRigError(f"Cannot read comparison: {exc}") from exc
    result = judge(comparison, manifest)
    result["comparison_sha256"] = hashlib.sha256(comparison_path.read_bytes()).hexdigest()
    return result
