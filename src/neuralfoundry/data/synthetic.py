"""Synthetic customer-churn fixture with a known signal, a nuisance identifier and planted duplicates.

Everything here is generated; no real customers are involved.

Ground truth (log-odds of churn):
    -1.6
    + 1.1 * [contract == month-to-month]
    - 0.03 * tenure_months
    + 0.5 * max(support_calls - 2, 0)
    + 2.2 * [support_calls >= 3 and tenure_months < 18]          (interaction a linear model misses)
    + 0.045 * (monthly_charges - 70) * [month-to-month]
    - 0.03 * (monthly_charges - 70) * [not month-to-month]        (effect flips sign by contract)
    + 1.5 * sin(usage_gb / 4)                                     (non-linear)
`region` and `noise_score` carry no signal. `customer_id` is a unique nuisance identifier.
"""

from __future__ import annotations

import csv
import io
import math

import numpy as np

COLUMNS = [
    "customer_id",
    "tenure_months",
    "monthly_charges",
    "support_calls",
    "contract",
    "region",
    "usage_gb",
    "noise_score",
    "churned",
]
CONTRACTS = ["month-to-month", "one-year", "two-year"]
REGIONS = ["north", "south", "east", "west"]
CAUSAL = ["tenure_months", "monthly_charges", "support_calls", "contract", "usage_gb"]


def _logit(tenure, charges, calls, contract, usage):
    m2m = contract == "month-to-month"
    z = -1.6 + 1.1 * m2m - 0.03 * tenure + 0.5 * max(calls - 2, 0)
    z += 2.2 * (calls >= 3 and tenure < 18)
    z += 0.045 * (charges - 70.0) * m2m - 0.03 * (charges - 70.0) * (not m2m)
    z += 1.5 * math.sin(usage / 4.0)
    return z


def generate_rows(n: int = 3000, seed: int = 7, *, duplicates: int = 30, drift: float = 0.0,
                  id_offset: int = 0) -> list[dict]:
    """Return `n` rows (plus `duplicates` planted copies with fresh ids).

    `drift` in [0, 1] shifts the population: higher charges, more month-to-month contracts,
    a new unseen region ("central") and more missing charges. Used for drift-report demos.
    """
    rng = np.random.default_rng(seed)
    ids = rng.permutation(np.arange(100000, 100000 + 4 * (n + duplicates)))[: n + duplicates] + id_offset
    contract_p = np.array([0.45, 0.30, 0.25])
    if drift:
        contract_p = (1 - drift) * contract_p + drift * np.array([0.8, 0.15, 0.05])
    rows: list[dict] = []
    for i in range(n):
        tenure = int(rng.integers(1, 73))
        charges = float(np.clip(rng.normal(70 + 25 * drift, 22), 18, 140))
        calls = int(rng.poisson(1.6 + 0.6 * drift))
        contract = str(rng.choice(CONTRACTS, p=contract_p))
        if drift and rng.random() < 0.25 * drift:
            region = "central"
        else:
            region = str(rng.choice(REGIONS))
        usage = float(rng.lognormal(2.6, 0.6))
        noise = float(rng.normal())
        y = int(rng.random() < 1 / (1 + math.exp(-_logit(tenure, charges, calls, contract, usage))))
        missing_p = 0.05 + 0.10 * drift
        rows.append({
            "customer_id": f"C{ids[i]}",
            "tenure_months": str(tenure),
            "monthly_charges": "" if rng.random() < missing_p else f"{charges:.2f}",
            "support_calls": str(calls),
            "contract": contract,
            "region": region,
            "usage_gb": f"{usage:.2f}",
            "noise_score": f"{noise:.4f}",
            "churned": str(y),
        })
    # planted duplicates: same features and label, new identifier (a classic leakage trap)
    for j in range(duplicates):
        src = dict(rows[int(rng.integers(0, n))])
        src["customer_id"] = f"C{ids[n + j]}"
        rows.insert(int(rng.integers(0, len(rows) + 1)), src)
    return rows


def to_csv(rows: list[dict], columns: list[str] | None = None) -> str:
    buf = io.StringIO()
    writer = csv.DictWriter(buf, fieldnames=columns or COLUMNS, lineterminator="\n")
    writer.writeheader()
    for r in rows:
        writer.writerow({k: r.get(k, "") for k in (columns or COLUMNS)})
    return buf.getvalue()


def churn_csv(n: int = 3000, seed: int = 7, **kw) -> str:
    return to_csv(generate_rows(n, seed, **kw))


def inference_csv(n: int = 400, seed: int = 101, drift: float = 0.0) -> str:
    """A batch without the target column, as it would arrive for scoring."""
    rows = generate_rows(n, seed, duplicates=0, drift=drift, id_offset=900000)
    return to_csv(rows, [c for c in COLUMNS if c != "churned"])


def labeled_batch(n: int = 400, seed: int = 101, drift: float = 0.0, *, coverage: float = 0.8,
                  extra_unknown: int = 3, duplicates: int = 2) -> tuple[str, str]:
    """A scoring batch plus the outcomes that arrive later (delayed labels), keyed by row position.

    Only `coverage` of the rows get a label, a few labels name rows that were never scored, and a few rows are
    labelled twice (once with a conflicting value) so the join has real mess to report."""
    rows = generate_rows(n, seed, duplicates=0, drift=drift, id_offset=900000)
    features = to_csv(rows, [c for c in COLUMNS if c != "churned"])
    rng = np.random.default_rng(seed + 1)
    picked = sorted(rng.choice(n, size=int(n * coverage), replace=False).tolist())
    lines = ["row_id,label"] + [f"{i},{rows[i]['churned']}" for i in picked]
    lines += [f"{n + 1000 + j},1" for j in range(extra_unknown)]
    for j in range(duplicates):
        i = picked[j]
        lines.append(f"{i},{rows[i]['churned'] if j % 2 == 0 else 1 - int(rows[i]['churned'])}")
    return features, "\n".join(lines) + "\n"


def series_csv(n: int = 730, seed: int = 21) -> str:
    from ..forecast import series_csv as _csv
    from ..forecast import synthetic_series

    return _csv(synthetic_series(n, seed))
