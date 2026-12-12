"""Traffic simulator CLI: normal or drifted traffic, feedback, drift checks and retraining.

The script talks to the running API (default http://127.0.0.1:8000), so it exercises the
same code path as the dashboard and production clients.

Examples (run from the project root with the API already running):
    python -m scripts.simulate_traffic --dataset-id 1 --normal 200
    python -m scripts.simulate_traffic --dataset-id 1 --drifted 300 --feedback-rate 0.6
    python -m scripts.simulate_traffic --dataset-id 1 --demo --auto-approve
"""

from __future__ import annotations

import argparse
import os
import sys
import time
from typing import Any

import httpx

DEFAULT_BASE_URL = "http://127.0.0.1:8000"
POLL_SECONDS = 2.0
TIMEOUT_SECONDS = 600.0


def _client(base_url: str) -> httpx.Client:
    """HTTP client that sends X-API-Key when RECALIBRA_API_KEY is set."""
    key = os.getenv("RECALIBRA_API_KEY", "").strip()
    headers = {"X-API-Key": key} if key else {}
    return httpx.Client(base_url=base_url, timeout=120.0, headers=headers)


def _check(response: httpx.Response) -> dict[str, Any]:
    if response.status_code >= 400:
        raise SystemExit(f"API error {response.status_code}: {response.text}")
    return response.json()


def send_traffic(
    client: httpx.Client,
    dataset_id: int,
    *,
    n: int,
    drifted: bool,
    factor: float,
    feedback_rate: float,
    concept_shift: bool = False,
) -> dict[str, Any]:
    """Send one batch of simulated traffic and print a short summary."""
    body = {
        "dataset_id": dataset_id,
        "n": n,
        "drifted": drifted,
        "drift_factor": factor,
        "feedback_rate": feedback_rate,
        "concept_shift": concept_shift,
    }
    result = _check(client.post("/simulator/traffic", json=body))
    label = "DRIFTED" if drifted else "NORMAL"
    print(
        f"[{label}] sent={result['sent']} feedback={result['feedback_stored']} "
        f"champion={result['champion_version_id']}"
    )
    return result


def drift_check(client: httpx.Client, dataset_id: int) -> dict[str, Any]:
    """Run a drift check and print health and status."""
    report = _check(client.post(f"/monitor/{dataset_id}/check"))
    print(
        f"[DRIFT] health={report['health_score']:.1f} status={report['status']} "
        f"rows={report['n_rows']} labeled={report['n_labeled']}"
    )
    return report


def wait_for_retrain(client: httpx.Client, dataset_id: int, before_ids: set[int]) -> dict[str, Any]:
    """Poll retrain history until a new job finishes (done or failed)."""
    deadline = time.time() + TIMEOUT_SECONDS
    while time.time() < deadline:
        jobs = _check(client.get("/retrain/jobs", params={"dataset_id": dataset_id}))
        fresh = [j for j in jobs if j["id"] not in before_ids and j["status"] in {"done", "failed"}]
        if fresh:
            return fresh[0]
        time.sleep(POLL_SECONDS)
    raise SystemExit("Timed out waiting for the retrain job.")


def retrain(client: httpx.Client, dataset_id: int, auto_approve: bool) -> dict[str, Any]:
    """Trigger a retrain, wait for it, then optionally approve the challenger."""
    before = {
        j["id"] for j in _check(client.get("/retrain/jobs", params={"dataset_id": dataset_id}))
    }
    _check(client.post("/retrain", json={"dataset_id": dataset_id, "reason": "simulator"}))
    job = wait_for_retrain(client, dataset_id, before)
    print(f"[RETRAIN] job={job['id']} status={job['status']} decision={job['decision']}")
    if job["status"] == "failed":
        print(f"          reason: {job['error_message']}")
        return job
    report = job.get("report") or {}
    if report:
        print(
            f"          champion holdout={report['champion']['holdout_metric']:.4f} "
            f"challenger holdout={report['challenger']['holdout_metric']:.4f}"
        )
        if report["gates"]["reasons"]:
            print(f"          gates: {'; '.join(report['gates']['reasons'])}")
    if job["decision"] == "pending_confirmation" and auto_approve:
        version = job["challenger_version"]
        _check(client.post(f"/models/{version}/promote", json={"confirm": True}))
        print(f"[PROMOTE] challenger {version} is now the champion (human approval simulated)")
    return job


def demo(client: httpx.Client, dataset_id: int, auto_approve: bool) -> None:
    """Full story: healthy traffic, drift, detection, retrain, and self-healing."""
    print("== 1. Normal traffic ==")
    send_traffic(client, dataset_id, n=200, drifted=False, factor=1.0, feedback_rate=0.5)
    drift_check(client, dataset_id)
    print("== 2. Drifted traffic with feedback ==")
    send_traffic(
        client, dataset_id, n=300, drifted=True, factor=2.5, feedback_rate=0.6, concept_shift=True
    )
    drift_check(client, dataset_id)
    print("== 3. Retrain and approval ==")
    retrain(client, dataset_id, auto_approve)
    print("== Done. Open the dashboard (Live Monitor, Alerts & Retrain) to see the result. ==")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Recalibra traffic simulator")
    parser.add_argument("--dataset-id", type=int, required=True)
    parser.add_argument("--base-url", default=os.getenv("API_BASE_URL", DEFAULT_BASE_URL))
    parser.add_argument("--normal", type=int, default=0, help="number of normal requests")
    parser.add_argument("--drifted", type=int, default=0, help="number of drifted requests")
    parser.add_argument("--drift-factor", type=float, default=2.5)
    parser.add_argument("--feedback-rate", type=float, default=0.5)
    parser.add_argument(
        "--concept-shift", action="store_true", help="drifted labels change (real concept drift)"
    )
    parser.add_argument("--check", action="store_true", help="run a drift check at the end")
    parser.add_argument("--retrain", action="store_true", help="trigger a retrain at the end")
    parser.add_argument(
        "--auto-approve", action="store_true", help="promote a gate-passed challenger"
    )
    parser.add_argument("--demo", action="store_true", help="run the full end-to-end story")
    args = parser.parse_args(argv)

    with _client(args.base_url) as client:
        try:
            client.get("/healthz").raise_for_status()
        except httpx.HTTPError as exc:
            print(f"Cannot reach the API at {args.base_url}: {exc}")
            return 2
        if args.demo:
            demo(client, args.dataset_id, args.auto_approve)
            return 0
        if args.normal:
            send_traffic(
                client,
                args.dataset_id,
                n=args.normal,
                drifted=False,
                factor=1.0,
                feedback_rate=args.feedback_rate,
            )
        if args.drifted:
            send_traffic(
                client,
                args.dataset_id,
                n=args.drifted,
                drifted=True,
                factor=args.drift_factor,
                feedback_rate=args.feedback_rate,
            )
        if args.check:
            drift_check(client, args.dataset_id)
        if args.retrain:
            retrain(client, args.dataset_id, args.auto_approve)
    return 0


if __name__ == "__main__":
    sys.exit(main())
