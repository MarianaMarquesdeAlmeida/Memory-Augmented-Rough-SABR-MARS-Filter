"""Run the thesis baseline: q160 update / q300 predictive evaluation.

By default, plan 40 sequential runs (four disjoint 400-timestamp windows,
five paired seeds, two models). Outputs match the thesis notebooks.
Without --execute, only the command plan is written.

From the repository root:
    python scripts/run_rolling_windows.py
    python scripts/run_rolling_windows.py --execute
    python scripts/run_rolling_windows.py --execute --seeds 123

Optional --config accepts a CSV with window_label, start_timestamp and
end_timestamp (one-based inclusive). Use a separate --output-root for
non-baseline settings to avoid mixing experiments.
"""

from __future__ import annotations

import argparse
import csv
import json
import subprocess
import sys
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Iterable


DEFAULT_SEEDS = [123, 456, 789, 101112, 131415]
DEFAULT_RAW_CSV = Path("data") / "raw" / "btc_options_snapshots_5d.csv"
DEFAULT_OUTPUT_ROOT = Path("outputs")


@dataclass(frozen=True)
class Window:
    label: str
    start_timestamp: int
    end_timestamp: int

    @property
    def start_index(self) -> int:
        """Convert one-based inclusive timestamp label to zero-based CLI start."""
        return self.start_timestamp - 1

    @property
    def n_timestamps(self) -> int:
        return self.end_timestamp - self.start_timestamp + 1


@dataclass(frozen=True)
class RunSpec:
    model: str
    seed: int
    window: Window
    output_dir: Path
    command: list[str]

    @property
    def run_id(self) -> str:
        return f"{self.window.label}_{self.model}_seed{self.seed}"


def repo_root_from_script() -> Path:
    return Path(__file__).resolve().parents[1]


def parse_int_list(values: Iterable[str]) -> list[int]:
    out: list[int] = []
    for value in values:
        for part in str(value).split(","):
            part = part.strip()
            if part:
                out.append(int(part))
    return out


def thesis_windows() -> list[Window]:
    return [
        Window(f"w{start}_{start + 399}", start, start + 399)
        for start in (1, 401, 801, 1201)
    ]


def load_windows(path: Path) -> list[Window]:
    with path.open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        required = {"window_label", "start_timestamp", "end_timestamp"}
        missing = required.difference(reader.fieldnames or [])
        if missing:
            raise ValueError(f"{path} is missing required columns: {sorted(missing)}")

        windows = []
        for row in reader:
            window = Window(
                label=row["window_label"].strip(),
                start_timestamp=int(row["start_timestamp"]),
                end_timestamp=int(row["end_timestamp"]),
            )
            if window.start_timestamp < 1:
                raise ValueError(f"{window.label}: start_timestamp must be one-based and positive.")
            if window.n_timestamps <= 0:
                raise ValueError(f"{window.label}: end_timestamp must be >= start_timestamp.")
            windows.append(window)

    if not windows:
        raise ValueError(f"No windows found in {path}")
    return windows


def common_args(args: argparse.Namespace, window: Window, seed: int, output_dir: Path) -> list[str]:
    return [
        "--raw-csv",
        str(args.raw_csv),
        "--output-dir",
        str(output_dir),
        "--start-index",
        str(window.start_index),
        "--n-timestamps",
        str(window.n_timestamps),
        "--n-particles",
        str(args.n_particles),
        "--n-mc-paths",
        str(args.n_mc_paths),
        "--n-eval-mc-paths",
        str(args.n_eval_mc_paths),
        "--max-options-per-timestamp",
        str(args.max_options_per_timestamp),
        "--max-eval-options-per-timestamp",
        str(args.max_eval_options_per_timestamp),
        "--mc-days-per-step",
        str(args.mc_days_per_step),
        "--max-mc-steps",
        str(args.max_mc_steps),
        "--beta",
        str(args.beta),
        "--likelihood-components",
        args.likelihood_components,
        "--price-likelihood-mode",
        args.price_likelihood_mode,
        "--quote-weighting",
        args.quote_weighting,
        "--price-unit",
        args.price_unit,
        "--random-seed",
        str(seed),
        "--print-every",
        str(args.print_every),
    ]


def build_run_specs(args: argparse.Namespace, windows: list[Window], seeds: list[int]) -> list[RunSpec]:
    specs: list[RunSpec] = []
    models = set(args.models)

    for window in windows:
        first_window = (window.start_timestamp, window.end_timestamp) == (1, 400)
        if first_window:
            window_root = args.output_root / "common_eval_q160_eval300"
        else:
            window_root = args.output_root / "nonoverlap_q160_eval300" / window.label
        for seed in seeds:
            if "normal" in models:
                output_dir = window_root / (
                    f"normal_400ts_q160_eval300_seed{seed}" if first_window
                    else f"normal_sabr_no_A_RW_seed{seed}"
                )
                command = [
                    args.python,
                    str(Path("src") / "normal_sabr_pf_common_eval.py"),
                    *common_args(args, window, seed, output_dir),
                    "--log-A-process-sd",
                    str(args.log_a_process_sd),
                ]
                specs.append(RunSpec("normal", seed, window, output_dir, command))

            if "rough" in models:
                output_dir = window_root / (
                    f"rough_400ts_q160_eval300_seed{seed}" if first_window
                    else f"rough_sabr_logU0_seed{seed}"
                )
                command = [
                    args.python,
                    str(Path("src") / "rough_sabr_pf_common_eval.py"),
                    *common_args(args, window, seed, output_dir),
                    "--H",
                    str(args.H),
                    "--bw-n-factors",
                    str(args.bw_n_factors),
                    "--log-U-init-sd",
                    str(args.log_u_init_sd),
                    "--log-U-process-sd",
                    str(args.log_u_process_sd),
                ]
                specs.append(RunSpec("rough", seed, window, output_dir, command))

    return specs


def is_complete(output_dir: Path, n_timestamps: int) -> bool:
    required = (
        "loglikelihood.csv",
        "model_comparison_summary.csv",
        "runtime_by_timestamp.csv",
        "predictive_loglikelihood_eval.csv",
        "model_comparison_summary_eval.csv",
        "predictive_option_prices_eval.csv",
        "evaluation_observations.csv",
    )
    if not all((output_dir / name).is_file() and
               (output_dir / name).stat().st_size > 0 for name in required):
        return False
    # Reject runs that stopped early or had too few available timestamps.
    with (output_dir / "predictive_loglikelihood_eval.csv").open(
        newline="", encoding="utf-8"
    ) as handle:
        return sum(1 for _ in csv.DictReader(handle)) == n_timestamps


def quote_command(command: list[str]) -> str:
    return subprocess.list2cmdline(command)


def write_plan(specs: list[RunSpec], plan_path: Path) -> None:
    plan_path.parent.mkdir(parents=True, exist_ok=True)
    rows = []
    for spec in specs:
        rows.append(
            {
                "run_id": spec.run_id,
                "window_label": spec.window.label,
                "start_timestamp_one_based": spec.window.start_timestamp,
                "end_timestamp_one_based": spec.window.end_timestamp,
                "start_index_zero_based": spec.window.start_index,
                "n_timestamps": spec.window.n_timestamps,
                "model": spec.model,
                "seed": spec.seed,
                "output_dir": str(spec.output_dir),
                "complete": is_complete(spec.output_dir, spec.window.n_timestamps),
                "command": quote_command(spec.command),
            }
        )

    with plan_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def run_one(spec: RunSpec, repo_root: Path, logs_dir: Path, force: bool) -> dict[str, str | int | float]:
    spec.output_dir.mkdir(parents=True, exist_ok=True)
    logs_dir.mkdir(parents=True, exist_ok=True)

    if is_complete(spec.output_dir, spec.window.n_timestamps) and not force:
        return {
            "run_id": spec.run_id,
            "status": "skipped_complete",
            "returncode": 0,
            "output_dir": str(spec.output_dir),
        }

    command_txt = spec.output_dir / "command.txt"
    command_txt.write_text(quote_command(spec.command) + "\n", encoding="utf-8")

    metadata = {
        "run_id": spec.run_id,
        "model": spec.model,
        "seed": spec.seed,
        "window_label": spec.window.label,
        "start_timestamp_one_based": spec.window.start_timestamp,
        "end_timestamp_one_based": spec.window.end_timestamp,
        "start_index_zero_based": spec.window.start_index,
        "n_timestamps": spec.window.n_timestamps,
        "output_dir": str(spec.output_dir),
        "command": spec.command,
        "started_at": datetime.now().isoformat(timespec="seconds"),
    }
    (spec.output_dir / "rolling_window_metadata.json").write_text(
        json.dumps(metadata, indent=2),
        encoding="utf-8",
    )

    stdout_path = logs_dir / f"{spec.run_id}.stdout.log"
    stderr_path = logs_dir / f"{spec.run_id}.stderr.log"
    started = datetime.now()
    with stdout_path.open("w", encoding="utf-8") as stdout, stderr_path.open("w", encoding="utf-8") as stderr:
        proc = subprocess.run(
            spec.command,
            cwd=repo_root,
            stdout=stdout,
            stderr=stderr,
            text=True,
            check=False,
        )

    elapsed = (datetime.now() - started).total_seconds()
    complete = proc.returncode == 0 and is_complete(spec.output_dir, spec.window.n_timestamps)
    status = "completed" if complete else "failed"
    returncode = proc.returncode if proc.returncode else (0 if complete else 1)
    return {
        "run_id": spec.run_id,
        "status": status,
        "returncode": returncode,
        "elapsed_seconds": round(elapsed, 3),
        "output_dir": str(spec.output_dir),
        "stdout_log": str(stdout_path),
        "stderr_log": str(stderr_path),
    }


def write_manifest(rows: list[dict[str, object]], manifest_path: Path) -> None:
    if not rows:
        return
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = sorted({key for row in rows for key in row})
    with manifest_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=None, help="Optional CSV; defaults to the four thesis windows.")
    parser.add_argument("--raw-csv", type=Path, default=DEFAULT_RAW_CSV)
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument(
        "--python",
        default=sys.executable,
        help=(
            "Python executable used to launch model scripts. Defaults to the current interpreter, "
            "so an activated virtual environment is respected."
        ),
    )

    parser.add_argument("--models", nargs="+", choices=["normal", "rough"], default=["normal", "rough"])
    parser.add_argument("--seeds", nargs="+", default=[str(seed) for seed in DEFAULT_SEEDS])
    parser.add_argument("--execute", action="store_true", help="Actually run jobs. Without this, only writes the plan.")
    parser.add_argument("--force", action="store_true", help="Rerun jobs even if expected output files exist.")
    parser.add_argument("--stop-on-failure", action="store_true", help="Stop the batch when a run fails.")

    parser.add_argument("--n-particles", type=int, default=300)
    parser.add_argument("--n-mc-paths", type=int, default=512)
    parser.add_argument("--n-eval-mc-paths", type=int, default=1024)
    parser.add_argument("--max-options-per-timestamp", type=int, default=160)
    parser.add_argument("--max-eval-options-per-timestamp", type=int, default=300)
    parser.add_argument("--mc-days-per-step", type=float, default=2.0)
    parser.add_argument("--max-mc-steps", type=int, default=80)
    parser.add_argument("--print-every", type=int, default=5)

    parser.add_argument("--beta", type=float, default=0.7)
    parser.add_argument("--H", type=float, default=0.20)
    parser.add_argument("--bw-n-factors", type=int, default=8)
    parser.add_argument("--log-A-process-sd", dest="log_a_process_sd", type=float, default=0.0)
    parser.add_argument("--log-U-init-sd", dest="log_u_init_sd", type=float, default=0.0)
    parser.add_argument("--log-U-process-sd", dest="log_u_process_sd", type=float, default=0.0)

    parser.add_argument("--likelihood-components", choices=["price", "iv", "both"], default="price")
    parser.add_argument("--price-likelihood-mode", choices=["bidask-interval", "mark"], default="bidask-interval")
    parser.add_argument("--quote-weighting", choices=["equal-expiry", "equal-quote"], default="equal-expiry")
    parser.add_argument("--price-unit", choices=["btc", "usd"], default="btc")

    return parser.parse_args()


def main() -> int:
    args = parse_args()
    repo_root = repo_root_from_script()

    if args.config is not None:
        args.config = (repo_root / args.config).resolve()
    args.raw_csv = (repo_root / args.raw_csv).resolve() if not args.raw_csv.is_absolute() else args.raw_csv
    args.output_root = (repo_root / args.output_root).resolve() if not args.output_root.is_absolute() else args.output_root

    if args.execute and not args.raw_csv.is_file():
        raise FileNotFoundError(f"Raw CSV not found: {args.raw_csv}")

    seeds = list(dict.fromkeys(parse_int_list(args.seeds)))
    if not seeds or any(seed < 0 for seed in seeds):
        raise ValueError("Provide at least one non-negative seed.")
    windows = load_windows(args.config) if args.config else thesis_windows()
    if args.execute:
        for model in args.models:
            engine = repo_root / "src" / f"{model}_sabr_pf_common_eval.py"
            if not engine.is_file():
                raise FileNotFoundError(f"Missing filter engine: {engine}")

    # Protect the historical baseline directories from sensitivity/test runs.
    baseline_settings = (
        args.config is None and args.n_particles == 300
        and args.n_mc_paths == 512 and args.n_eval_mc_paths == 1024
        and args.max_options_per_timestamp == 160
        and args.max_eval_options_per_timestamp == 300
        and args.mc_days_per_step == 2.0 and args.max_mc_steps == 80
        and args.beta == 0.7 and args.H == 0.20 and args.bw_n_factors == 8
        and args.log_a_process_sd == 0 and args.log_u_init_sd == 0
        and args.log_u_process_sd == 0 and args.likelihood_components == "price"
        and args.price_likelihood_mode == "bidask-interval"
        and args.quote_weighting == "equal-expiry" and args.price_unit == "btc"
    )
    if not baseline_settings and args.output_root == (repo_root / DEFAULT_OUTPUT_ROOT).resolve():
        raise ValueError("For non-baseline settings, specify a separate --output-root.")

    specs = build_run_specs(args, windows, seeds)

    runner_dir = args.output_root / "_q160_eval300_runner"
    runner_dir.mkdir(parents=True, exist_ok=True)
    logs_dir = runner_dir / "_logs"
    plan_path = runner_dir / "rolling_window_run_plan.csv"
    manifest_path = runner_dir / "rolling_window_run_manifest.csv"

    write_plan(specs, plan_path)

    print(f"Windows: {len(windows)}")
    print(f"Seeds: {seeds}")
    print(f"Models: {args.models}")
    print(f"Total planned runs: {len(specs)}")
    print(f"Plan written to: {plan_path}")

    unusual = [w for w in windows if w.n_timestamps != 400]
    if unusual:
        print("Note: these windows are not 400 timestamps long:")
        for window in unusual:
            print(f"  {window.label}: {window.start_timestamp}-{window.end_timestamp} ({window.n_timestamps})")

    if not args.execute:
        print("Dry run only. Re-run with --execute to start the batch.")
        return 0

    rows: list[dict[str, object]] = []
    for index, spec in enumerate(specs, start=1):
        print(f"[{index}/{len(specs)}] {spec.run_id}")
        result = run_one(spec, repo_root=repo_root, logs_dir=logs_dir, force=args.force)
        rows.append(result)
        write_manifest(rows, manifest_path)
        print(f"  {result['status']} (returncode={result['returncode']})")
        if result["status"] == "failed" and args.stop_on_failure:
            print(f"Stopping after failure. Manifest written to: {manifest_path}")
            return int(result["returncode"])

    print(f"Manifest written to: {manifest_path}")
    failures = [row for row in rows if row.get("status") == "failed"]
    if failures:
        print(f"Completed with {len(failures)} failed runs.")
        return 1
    print("All requested runs completed or were skipped as already complete.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
