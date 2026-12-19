"""Child-process entry point for one job: `python -m neuralfoundry.worker --workspace W --job J --token T`.

The child opens its own database connection, runs the job body and publishes the final state with the lease
token it was given. If the supervisor has since re-leased the job, the publish is refused (StaleLease).
"""

from __future__ import annotations

import argparse
import json
import sys
import warnings

from . import jobs
from .errors import NFError
from .store import Workspace


def main(argv: list[str] | None = None) -> int:
    warnings.filterwarnings("ignore")
    ap = argparse.ArgumentParser(prog="neuralfoundry.worker")
    ap.add_argument("--workspace", required=True)
    ap.add_argument("--job", required=True)
    ap.add_argument("--token", type=int, required=True)
    args = ap.parse_args(argv)
    ws = Workspace(args.workspace)
    job = jobs.get_job(ws, args.job)
    if job["state"] != "RUNNING" or job["lease_token"] != args.token:
        print(json.dumps({"type": "refused", "reason": "stale lease"}), file=sys.stderr)
        return 4

    def emit(event: dict) -> None:
        ws.event(args.job, "job.progress", event)

    try:
        result = jobs.execute(ws, job, emit)
    except NFError as exc:
        jobs.fail(ws, args.job, args.token, exc.to_dict())
        return exc.exit_code
    except Exception as exc:  # report, never claim success
        jobs.fail(ws, args.job, args.token, {"error": "JOB_FAILED", "message": f"{type(exc).__name__}: {exc}"})
        return 3
    jobs.complete(ws, args.job, args.token, json.loads(json.dumps(result, default=str)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
