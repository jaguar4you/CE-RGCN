from __future__ import annotations

import argparse
import csv
import json
import os
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path


CONTROLS = [
    "R-GCN-PM-B",
    "CompGCN-PM-B",
    "R-GCN-PM-F",
    "CompGCN-PM-F",
]

BENCHMARK_SEEDS = [
    101,
    211,
    307,
    401,
    503,
]

TRAINING_SEEDS = [
    17,
    43,
]


def now_iso():
    return datetime.now().astimezone().isoformat(
        timespec="seconds"
    )


def load_json(path: Path):
    return json.loads(
        path.read_text(
            encoding="utf-8"
        )
    )


def save_json(path: Path, obj):
    path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    path.write_text(
        json.dumps(
            obj,
            indent=2,
        ),
        encoding="utf-8",
    )


def is_pass(
    run_dir: Path,
):

    metrics = (
        run_dir
        / "metrics.json"
    )

    checkpoint = (
        run_dir
        / "checkpoint.pt"
    )

    if (
        not metrics.exists()
        or
        not checkpoint.exists()
    ):
        return False

    try:

        obj = load_json(
            metrics
        )

        return (
            obj.get("status")
            == "PASS"
        )

    except Exception:
        return False


def count_pass(
    out_root: Path,
):

    count = 0

    for bseed in BENCHMARK_SEEDS:

        for tseed in TRAINING_SEEDS:

            for control in CONTROLS:

                run_dir = (
                    out_root
                    / f"benchmark_{bseed}"
                    / f"train_{tseed}"
                    / control
                )

                if is_pass(
                    run_dir
                ):
                    count += 1

    return count


def kill_process_tree(
    proc,
):

    if proc.poll() is not None:
        return

    if os.name == "nt":

        try:
            subprocess.run(
                [
                    "taskkill",
                    "/PID",
                    str(proc.pid),
                    "/T",
                    "/F",
                ],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                check=False,
            )

        except Exception:
            pass

    try:
        proc.kill()
    except Exception:
        pass

    try:
        proc.wait(
            timeout=30
        )
    except Exception:
        pass


def update_timeout_status(
    run_dir,
    control,
    bseed,
    tseed,
    attempt,
    timeout_hours,
    elapsed,
):

    save_json(
        run_dir
        / (
            f"timeout_"
            f"attempt{attempt}.json"
        ),
        {
            "status":
                "TIMEOUT",

            "control":
                control,

            "benchmark_seed":
                bseed,

            "training_seed":
                tseed,

            "attempt":
                attempt,

            "timeout_hours":
                timeout_hours,

            "elapsed_seconds":
                elapsed,

            "terminated_at":
                now_iso(),
        },
    )

    save_json(
        run_dir
        / "run_status.json",
        {
            "status":
                "TIMEOUT",

            "control":
                control,

            "benchmark_seed":
                bseed,

            "training_seed":
                tseed,

            "attempt":
                attempt,

            "elapsed_seconds":
                elapsed,

            "finished_at":
                now_iso(),

            "test_scored":
                False,
        },
    )


def run_worker(
    python_exe,
    worker,
    root,
    out_root,
    log_root,
    control,
    bseed,
    tseed,
    attempt,
    timeout_hours,
    heartbeat_seconds,
):

    run_dir = (
        out_root
        / f"benchmark_{bseed}"
        / f"train_{tseed}"
        / control
    )

    run_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    log_dir = (
        log_root
        / f"benchmark_{bseed}"
        / f"train_{tseed}"
    )

    log_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    log_path = (
        log_dir
        /
        (
            f"{control}_"
            f"attempt{attempt}.log"
        )
    )

    cmd = [
        str(
            python_exe
        ),

        str(
            worker
        ),

        "--control",
        control,

        "--benchmark-seed",
        str(
            bseed
        ),

        "--training-seed",
        str(
            tseed
        ),
    ]

    with log_path.open(
        "w",
        encoding="utf-8",
        buffering=1,
    ) as log:

        log.write(
            "[ORCHESTRATOR] "
            f"started_at="
            f"{now_iso()}\n"
        )

        log.write(
            "[ORCHESTRATOR] "
            f"command="
            f"{' '.join(cmd)}\n"
        )

        log.flush()

        creationflags = 0

        if os.name == "nt":
            creationflags = (
                subprocess
                .CREATE_NEW_PROCESS_GROUP
            )

        proc = subprocess.Popen(
            cmd,
            cwd=str(
                root
            ),
            stdout=log,
            stderr=subprocess.STDOUT,
            text=True,
            creationflags=creationflags,
        )

        start = (
            time.monotonic()
        )

        deadline = (
            start
            +
            timeout_hours
            * 3600.0
        )

        while True:

            rc = proc.poll()

            if rc is not None:

                elapsed = (
                    time.monotonic()
                    - start
                )

                if (
                    rc == 0
                    and
                    is_pass(
                        run_dir
                    )
                ):

                    return {
                        "result":
                            "PASS",

                        "return_code":
                            rc,

                        "elapsed_seconds":
                            elapsed,

                        "log":
                            str(
                                log_path
                            ),
                    }

                return {
                    "result":
                        "FAILED",

                    "return_code":
                        rc,

                    "elapsed_seconds":
                        elapsed,

                    "log":
                        str(
                            log_path
                        ),
                }

            now = (
                time.monotonic()
            )

            if now >= deadline:

                elapsed = (
                    now
                    - start
                )

                kill_process_tree(
                    proc
                )

                update_timeout_status(
                    run_dir,
                    control,
                    bseed,
                    tseed,
                    attempt,
                    timeout_hours,
                    elapsed,
                )

                log.write(
                    "\n[ORCHESTRATOR TIMEOUT] "
                    f"elapsed="
                    f"{elapsed / 3600.0:.2f} h\n"
                )

                log.flush()

                return {
                    "result":
                        "TIMEOUT",

                    "return_code":
                        None,

                    "elapsed_seconds":
                        elapsed,

                    "log":
                        str(
                            log_path
                        ),
                }

            elapsed = (
                now
                - start
            )

            print(
                "    [RUNNING] "
                f"{control} "
                f"b={bseed} "
                f"t={tseed} "
                f"elapsed="
                f"{elapsed / 60.0:.1f} min "
                f"(timeout="
                f"{timeout_hours:.1f} h)",
                flush=True,
            )

            time.sleep(
                heartbeat_seconds
            )


def write_progress_csv(
    out_root,
    path,
):

    rows = []

    for bseed in BENCHMARK_SEEDS:

        for tseed in TRAINING_SEEDS:

            for control in CONTROLS:

                run_dir = (
                    out_root
                    / f"benchmark_{bseed}"
                    / f"train_{tseed}"
                    / control
                )

                status = (
                    "PENDING"
                )

                mrr = ""

                best_epoch = ""

                metrics = (
                    run_dir
                    / "metrics.json"
                )

                if metrics.exists():

                    try:

                        obj = load_json(
                            metrics
                        )

                        status = obj.get(
                            "status",
                            "UNKNOWN",
                        )

                        if (
                            status
                            == "PASS"
                        ):

                            mrr = (
                                obj[
                                    "unconstrained"
                                ][
                                    "MRR"
                                ]
                            )

                            best_epoch = (
                                obj[
                                    "training"
                                ][
                                    "best_epoch"
                                ]
                            )

                    except Exception:

                        status = (
                            "INVALID_METRICS"
                        )

                rows.append(
                    {
                        "control":
                            control,

                        "benchmark_seed":
                            bseed,

                        "training_seed":
                            tseed,

                        "status":
                            status,

                        "MRR":
                            mrr,

                        "best_epoch":
                            best_epoch,
                    }
                )

    path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    with path.open(
        "w",
        newline="",
        encoding="utf-8-sig",
    ) as f:

        writer = csv.DictWriter(
            f,
            fieldnames=[
                "control",
                "benchmark_seed",
                "training_seed",
                "status",
                "MRR",
                "best_epoch",
            ],
        )

        writer.writeheader()

        writer.writerows(
            rows
        )


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--timeout-hours",
        type=float,
        default=4.0,
    )

    parser.add_argument(
        "--heartbeat-seconds",
        type=int,
        default=60,
    )

    parser.add_argument(
        "--retries",
        type=int,
        default=1,
    )

    args = parser.parse_args()

    root = (
        Path.cwd()
        .resolve()
    )

    worker = (
        root
        / "src"
        / "31b_capacity_control_worker.py"
    )

    out_root = (
        root
        / "results"
        / "capacity_matched_controls"
        / "main"
    )

    log_root = (
        root
        / "results"
        / "capacity_matched_controls"
        / "hangsafe_logs"
    )

    progress_csv = (
        root
        / "results"
        / "capacity_matched_controls"
        / "hangsafe_progress.csv"
    )

    python_exe = (
        Path(
            sys.executable
        ).resolve()
    )

    if not worker.exists():
        raise FileNotFoundError(
            worker
        )

    print(
        "=" * 92
    )

    print(
        "HANG-SAFE FINAL "
        "CAPACITY-CONTROL ORCHESTRATOR"
    )

    print(
        "=" * 92
    )

    print(
        "python =",
        python_exe,
    )

    print(
        "timeout per attempt =",
        args.timeout_hours,
        "hours",
    )

    print(
        "automatic retries =",
        args.retries,
    )

    print(
        "heartbeat =",
        args.heartbeat_seconds,
        "seconds",
    )

    existing = count_pass(
        out_root
    )

    print(
        "existing PASS =",
        existing,
        "/ 40",
    )

    print()

    failures = []

    total_index = 0

    for bseed in BENCHMARK_SEEDS:

        for tseed in TRAINING_SEEDS:

            for control in CONTROLS:

                total_index += 1

                run_dir = (
                    out_root
                    / f"benchmark_{bseed}"
                    / f"train_{tseed}"
                    / control
                )

                if is_pass(
                    run_dir
                ):

                    print(
                        f"[{total_index:02d}/40] "
                        "[SKIP PASS] "
                        f"{control} "
                        f"b={bseed} "
                        f"t={tseed}",
                        flush=True,
                    )

                    write_progress_csv(
                        out_root,
                        progress_csv,
                    )

                    continue

                completed = False

                max_attempts = (
                    args.retries
                    + 1
                )

                for attempt in range(
                    1,
                    max_attempts + 1,
                ):

                    current_pass = (
                        count_pass(
                            out_root
                        )
                    )

                    print()

                    print(
                        f"[{total_index:02d}/40] "
                        "[START] "
                        f"{control} "
                        f"b={bseed} "
                        f"t={tseed} "
                        f"attempt="
                        f"{attempt}/"
                        f"{max_attempts} "
                        f"completed="
                        f"{current_pass}/40",
                        flush=True,
                    )

                    result = run_worker(
                        python_exe=python_exe,
                        worker=worker,
                        root=root,
                        out_root=out_root,
                        log_root=log_root,
                        control=control,
                        bseed=bseed,
                        tseed=tseed,
                        attempt=attempt,
                        timeout_hours=(
                            args
                            .timeout_hours
                        ),
                        heartbeat_seconds=(
                            args
                            .heartbeat_seconds
                        ),
                    )

                    write_progress_csv(
                        out_root,
                        progress_csv,
                    )

                    if (
                        result[
                            "result"
                        ]
                        == "PASS"
                    ):

                        completed = True

                        new_pass = (
                            count_pass(
                                out_root
                            )
                        )

                        print(
                            "[PASS] "
                            f"{control} "
                            f"b={bseed} "
                            f"t={tseed} "
                            f"elapsed="
                            f"{result['elapsed_seconds'] / 60.0:.1f} min "
                            f"progress="
                            f"{new_pass}/40",
                            flush=True,
                        )

                        break

                    print(
                        f"[{result['result']}] "
                        f"{control} "
                        f"b={bseed} "
                        f"t={tseed} "
                        f"attempt="
                        f"{attempt}; "
                        f"log="
                        f"{result['log']}",
                        flush=True,
                    )

                    if (
                        attempt
                        < max_attempts
                    ):

                        print(
                            "    Retrying identical "
                            "configuration in a fresh "
                            "Python process...",
                            flush=True,
                        )

                        time.sleep(
                            10
                        )

                if not completed:

                    failures.append(
                        {
                            "control":
                                control,

                            "benchmark_seed":
                                bseed,

                            "training_seed":
                                tseed,

                            "status":
                                (
                                    "INCOMPLETE_"
                                    "AFTER_RETRIES"
                                ),
                        }
                    )

                    print(
                        "[CONTINUE] "
                        "Run remains incomplete; "
                        "moving to next independent run.",
                        flush=True,
                    )

    write_progress_csv(
        out_root,
        progress_csv,
    )

    final_pass = count_pass(
        out_root
    )

    summary = {
        "finished_at":
            now_iso(),

        "PASS":
            final_pass,

        "required":
            40,

        "incomplete":
            failures,

        "timeout_hours":
            args.timeout_hours,

        "retries":
            args.retries,

        "progress_csv":
            str(
                progress_csv
            ),
    }

    save_json(
        root
        / "results"
        / "capacity_matched_controls"
        / "hangsafe_summary.json",

        summary,
    )

    print()

    print(
        "=" * 92
    )

    print(
        "HANG-SAFE RUN SUMMARY"
    )

    print(
        "=" * 92
    )

    print(
        f"PASS = "
        f"{final_pass} / 40"
    )

    print(
        f"INCOMPLETE = "
        f"{len(failures)}"
    )

    for item in failures:

        print(
            "  - "
            f"{item['control']} "
            f"b="
            f"{item['benchmark_seed']} "
            f"t="
            f"{item['training_seed']}"
        )

    if final_pass == 40:

        print()

        print(
            "[PASS] 40/40 FINAL "
            "TRAINING RUNS COMPLETE."
        )

        print(
            "No additional model-training "
            "experiment is planned."
        )

        return

    print()

    print(
        "[CHECK] Some runs remain incomplete."
    )

    print(
        "Do not rerun successful runs; "
        "inspect only the listed failures."
    )

    sys.exit(2)


if __name__ == "__main__":
    main()