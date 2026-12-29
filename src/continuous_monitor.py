"""
CONTINUOUS EARTHQUAKE AI MONITOR

Runs the existing final_prediction_engine.py at a configurable interval.
After each successful run, archives the generated scores, metadata, and
USGS event observations so that screening runs can be compared over time.

This script does not change the model or create earthquake warnings.
The AI values remain experimental relative screening scores.
"""

from __future__ import annotations

import argparse
import csv
import logging
import shutil
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
ENGINE_SCRIPT = ROOT / "src" / "final_prediction_engine.py"

LIVE_DIR = ROOT / "reports" / "live_prediction"
ARCHIVE_DIR = ROOT / "reports" / "monitoring_archive"
LOG_DIR = ROOT / "reports" / "monitoring_logs"

ENGINE_OUTPUTS = {
    "scores": LIVE_DIR / "current_global_activity_scores.csv",
    "metadata": LIVE_DIR / "current_prediction_metadata.json",
    "events": LIVE_DIR / "latest_usgs_events.csv",
}

RUN_LOG_CSV = LOG_DIR / "monitor_runs.csv"


def utc_now() -> datetime:
    return datetime.now(timezone.utc)


def make_run_id() -> str:
    # Microseconds make repeated runs uniquely identifiable.
    return utc_now().strftime("%Y%m%dT%H%M%S_%fZ")


def configure_logging() -> None:
    LOG_DIR.mkdir(parents=True, exist_ok=True)

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s UTC | %(levelname)s | %(message)s",
        handlers=[
            logging.StreamHandler(sys.stdout),
            logging.FileHandler(
                LOG_DIR / "continuous_monitor.log",
                encoding="utf-8",
            ),
        ],
    )


def append_run_record(
    run_id: str,
    started_at: str,
    finished_at: str,
    duration_seconds: float,
    status: str,
    return_code: int | None,
    archived_folder: str,
    details: str,
) -> None:
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    file_exists = RUN_LOG_CSV.exists()

    with RUN_LOG_CSV.open("a", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(
            file,
            fieldnames=[
                "run_id",
                "started_at_utc",
                "finished_at_utc",
                "duration_seconds",
                "status",
                "return_code",
                "archive_folder",
                "details",
            ],
        )

        if not file_exists:
            writer.writeheader()

        writer.writerow(
            {
                "run_id": run_id,
                "started_at_utc": started_at,
                "finished_at_utc": finished_at,
                "duration_seconds": round(duration_seconds, 2),
                "status": status,
                "return_code": return_code,
                "archive_folder": archived_folder,
                "details": details.replace("\n", " ").strip(),
            }
        )


def archive_engine_outputs(run_id: str) -> Path:
    destination = ARCHIVE_DIR / run_id
    destination.mkdir(parents=True, exist_ok=False)

    missing = [
        name
        for name, path in ENGINE_OUTPUTS.items()
        if not path.exists()
    ]

    if missing:
        raise FileNotFoundError(
            "The engine completed but these expected output files "
            f"were not found: {missing}"
        )

    for name, source in ENGINE_OUTPUTS.items():
        shutil.copy2(source, destination / source.name)

    return destination


def run_engine_once() -> bool:
    run_id = make_run_id()
    started = utc_now()
    started_text = started.isoformat()
    start_clock = time.perf_counter()

    logging.info("=" * 72)
    logging.info("Starting monitoring cycle: %s", run_id)

    if not ENGINE_SCRIPT.exists():
        message = f"Engine script not found: {ENGINE_SCRIPT}"
        logging.error(message)
        append_run_record(
            run_id,
            started_text,
            utc_now().isoformat(),
            0.0,
            "FAILED",
            None,
            "",
            message,
        )
        return False

    try:
        result = subprocess.run(
            [sys.executable, str(ENGINE_SCRIPT)],
            cwd=str(ROOT),
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=300,
            check=False,
        )

        if result.stdout.strip():
            logging.info("ENGINE OUTPUT:\n%s", result.stdout.strip())

        if result.stderr.strip():
            # Keep warnings visible, even when the engine succeeds.
            logging.warning("ENGINE STDERR:\n%s", result.stderr.strip())

        if result.returncode != 0:
            details = (
                f"Engine exited with code {result.returncode}. "
                f"stderr: {result.stderr[-3000:]}"
            )
            logging.error(details)
            finished = utc_now()
            append_run_record(
                run_id,
                started_text,
                finished.isoformat(),
                time.perf_counter() - start_clock,
                "FAILED",
                result.returncode,
                "",
                details,
            )
            return False

        archive_path = archive_engine_outputs(run_id)
        finished = utc_now()
        duration = time.perf_counter() - start_clock

        logging.info("Cycle completed successfully in %.2f seconds.", duration)
        logging.info("Archived this run to: %s", archive_path)

        append_run_record(
            run_id,
            started_text,
            finished.isoformat(),
            duration,
            "SUCCESS",
            result.returncode,
            str(archive_path.relative_to(ROOT)),
            "Engine completed and all three output files were archived.",
        )
        return True

    except subprocess.TimeoutExpired:
        finished = utc_now()
        duration = time.perf_counter() - start_clock
        details = "Engine exceeded the 5-minute timeout."
        logging.exception(details)
        append_run_record(
            run_id,
            started_text,
            finished.isoformat(),
            duration,
            "TIMEOUT",
            None,
            "",
            details,
        )
        return False

    except Exception as error:
        finished = utc_now()
        duration = time.perf_counter() - start_clock
        details = f"{type(error).__name__}: {error}"
        logging.exception("Monitoring cycle failed.")
        append_run_record(
            run_id,
            started_text,
            finished.isoformat(),
            duration,
            "FAILED",
            None,
            "",
            details,
        )
        return False


def main() -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Continuously run the Earthquake AI screening engine "
            "and archive each successful result."
        )
    )
    parser.add_argument(
        "--interval-minutes",
        type=float,
        default=30.0,
        help="Minutes between the start of monitoring cycles (default: 30).",
    )
    parser.add_argument(
        "--run-once",
        action="store_true",
        help="Run one cycle and exit instead of monitoring continuously.",
    )
    args = parser.parse_args()

    if args.interval_minutes <= 0:
        parser.error("--interval-minutes must be greater than zero.")

    configure_logging()

    logging.info("EARTHQUAKE AI CONTINUOUS MONITOR")
    logging.info("Project root: %s", ROOT)
    logging.info("Engine: %s", ENGINE_SCRIPT)
    logging.info("Archive folder: %s", ARCHIVE_DIR)
    logging.info(
        "Mode: %s",
        "one run" if args.run_once else
        f"continuous, every {args.interval_minutes:g} minutes",
    )
    logging.info(
        "Press Ctrl+C to stop. The current engine run will be allowed to finish."
    )

    if args.run_once:
        return 0 if run_engine_once() else 1

    interval_seconds = args.interval_minutes * 60.0

    try:
        while True:
            cycle_started = time.monotonic()
            run_engine_once()

            elapsed = time.monotonic() - cycle_started
            wait_seconds = max(0.0, interval_seconds - elapsed)

            next_run = utc_now().timestamp() + wait_seconds
            next_run_text = datetime.fromtimestamp(
                next_run, tz=timezone.utc
            ).isoformat()

            logging.info(
                "Next cycle scheduled in %.1f minutes (approximately %s).",
                wait_seconds / 60.0,
                next_run_text,
            )
            time.sleep(wait_seconds)

    except KeyboardInterrupt:
        logging.info("Monitor stopped by user. Goodbye.")
        return 0


if __name__ == "__main__":
    raise SystemExit(main())
