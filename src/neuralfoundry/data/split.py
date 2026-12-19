"""Frozen stratified splits and the split auditor (capability C03).

The splitter keeps exact duplicate feature rows together (when asked) so a copy of a training row cannot
show up in validation or test. The auditor re-checks the result with plain set operations that share no
code with the splitter, and blocks run creation on any failure.
"""

from __future__ import annotations

import numpy as np

from ..util import canonical_json, sha256_bytes, sha256_json
from .importer import Table

ROLES = ("train", "validation", "test")
DEFAULT_FRACTIONS = {"train": 0.6, "validation": 0.2, "test": 0.2}


def feature_columns(schema: dict, exclude: list[str]) -> list[str]:
    return [f["name"] for f in schema["fields"] if f["role"] == "feature" and f["name"] not in exclude]


def fingerprints(table: Table, columns: list[str]) -> list[str]:
    """Canonical per-row fingerprint over the given columns (order-independent of column listing)."""
    cols = sorted(columns)
    out = []
    for i in range(table.n_rows):
        out.append(sha256_bytes(canonical_json([table.raw[c][i] for c in cols]).encode())[:20])
    return out


def make_split(table: Table, schema: dict, policy: dict) -> list[str]:
    """Return a role ('train' / 'validation' / 'test') for every row position."""
    fr = policy["fractions"]
    rng = np.random.default_rng(policy["seed"])
    labels = table.raw[schema["target"]]
    if policy["group_duplicates"]:
        fps = fingerprints(table, feature_columns(schema, policy["exclude"]))
    else:
        fps = [str(i) for i in range(table.n_rows)]
    groups: dict[str, list[int]] = {}
    for i, fp in enumerate(fps):
        groups.setdefault(fp, []).append(i)
    by_class: dict[str, list[list[int]]] = {}
    for members in groups.values():
        key = labels[members[0]] if policy["stratify"] else "_all"
        by_class.setdefault(key, []).append(members)
    roles = [""] * table.n_rows
    for key in sorted(by_class):
        glist = by_class[key]
        order = rng.permutation(len(glist))
        total = sum(len(g) for g in glist)
        cut_train = fr["train"] * total
        cut_val = (fr["train"] + fr["validation"]) * total
        seen = 0
        for gi in order:
            members = glist[gi]
            role = "train" if seen < cut_train else ("validation" if seen < cut_val else "test")
            for m in members:
                roles[m] = role
            seen += len(members)
    return roles


def membership_hash(version_id: str, roles: list[str]) -> str:
    return sha256_json({"version": version_id, "roles": roles})


def audit_split(table: Table, schema: dict, profile: dict, policy: dict, roles: list[str]) -> dict:
    """Independent checks; any 'fail' blocks the split, 'warn' needs acknowledgement."""
    findings: list[dict] = []

    def add(level: str, code: str, message: str, **extra):
        findings.append({"level": level, "code": code, "message": message, **extra})

    names = {f["name"] for f in schema["fields"]}
    for col in policy["exclude"]:
        if col not in names:
            add("fail", "UNKNOWN_COLUMN", f"excluded column {col!r} does not exist")
        if col == schema["target"]:
            add("fail", "TARGET_EXCLUDED", "the target cannot be an excluded column")

    for col in profile.get("identifier_suspects", []):
        if col not in policy["exclude"]:
            add("fail", "IDENTIFIER_FEATURE",
                f"{col!r} looks like a row identifier ({profile['columns'][col]['unique']} unique values in "
                f"{profile['n_rows']} rows) and is not excluded; exclude it or it can act as a memorised key")

    # independent set-based disjointness and coverage check
    sets = {r: {i for i, x in enumerate(roles) if x == r} for r in ROLES}
    for a in range(len(ROLES)):
        for b in range(a + 1, len(ROLES)):
            inter = sets[ROLES[a]] & sets[ROLES[b]]
            if inter:
                add("fail", "OVERLAP", f"{ROLES[a]} and {ROLES[b]} share {len(inter)} rows")
    covered = set().union(*sets.values())
    if covered != set(range(len(roles))):
        add("fail", "COVERAGE", f"{len(roles) - len(covered)} rows have no role")

    # duplicate feature fingerprints that cross roles
    fps = fingerprints(table, feature_columns(schema, policy["exclude"]))
    fp_roles: dict[str, set[str]] = {}
    fp_count: dict[str, int] = {}
    fp_labels: dict[str, set[str]] = {}
    labels = table.raw[schema["target"]]
    for i, fp in enumerate(fps):
        fp_roles.setdefault(fp, set()).add(roles[i])
        fp_count[fp] = fp_count.get(fp, 0) + 1
        fp_labels.setdefault(fp, set()).add(labels[i])
    dup_groups = [fp for fp, c in fp_count.items() if c > 1]
    crossing = [fp for fp in dup_groups if len(fp_roles[fp]) > 1]
    conflicting = [fp for fp in dup_groups if len(fp_labels[fp]) > 1]
    if crossing:
        add("warn", "DUPLICATES_CROSS_SPLIT",
            f"{len(crossing)} duplicate feature groups span more than one role; "
            "copies of training rows will inflate validation/test scores", groups=len(crossing))
    if conflicting:
        add("warn", "CONFLICTING_DUPLICATES", f"{len(conflicting)} duplicate groups disagree on the label")

    dist = {}
    for r in ROLES:
        idx = sets[r]
        counts = {c: sum(1 for i in idx if labels[i] == c) for c in schema["classes"]}
        dist[r] = {"rows": len(idx), "labels": counts}
        if len(idx) == 0:
            add("fail", "EMPTY_ROLE", f"{r} has no rows")
        elif any(v == 0 for v in counts.values()):
            add("fail", "STRATIFICATION", f"{r} is missing a class: {counts}")

    status = "fail" if any(f["level"] == "fail" for f in findings) else (
        "warn" if findings else "pass")
    return {
        "status": status,
        "findings": findings,
        "distribution": dist,
        "duplicate_groups": len(dup_groups),
        "duplicate_groups_crossing": len(crossing),
        "checked_with": "independent set intersection over row positions",
    }
