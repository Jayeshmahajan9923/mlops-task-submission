import argparse
import json
import logging
import time
from pathlib import Path

import numpy as np
import pandas as pd
from ruamel.yaml import YAML


REQUIRED_CONFIG_FIELDS = ("seed", "window", "version")


class ValidationError(Exception):
    pass


def setup_logging(log_file: str) -> None:
    logging.basicConfig(
        filename=log_file,
        filemode="w",
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(message)s",
        force=True,
    )


def load_config(config_path: str) -> dict:
    path = Path(config_path)
    if not path.exists():
        raise ValidationError(f"Config file not found: {config_path}")
    if not path.is_file():
        raise ValidationError(f"Config path is not a file: {config_path}")

    config = parse_yaml_config(path)

    if not isinstance(config, dict):
        raise ValidationError("Invalid config structure: expected a mapping")

    missing_fields = [field for field in REQUIRED_CONFIG_FIELDS if field not in config]
    if missing_fields:
        raise ValidationError(f"Missing config fields: {', '.join(missing_fields)}")

    try:
        seed = int(config["seed"])
        window = int(config["window"])
        version = str(config["version"])
    except (TypeError, ValueError) as exc:
        raise ValidationError("Invalid config types: seed/window must be integers and version must be a string") from exc

    if window <= 0:
        raise ValidationError("Invalid config value: window must be greater than 0")

    validated = {"seed": seed, "window": window, "version": version}
    np.random.seed(seed)
    logging.info("Config loaded and validated: seed=%s window=%s version=%s", seed, window, version)
    return validated


def parse_yaml_config(path: Path) -> dict:
    yaml = YAML(typ="safe")
    try:
        with path.open("r", encoding="utf-8") as file:
            config = yaml.load(file)
    except OSError as exc:
        raise ValidationError(f"Unable to read config file: {exc}") from exc
    except Exception as exc:
        raise ValidationError(f"Invalid YAML config: {exc}") from exc

    return config


def load_dataset(input_path: str) -> pd.DataFrame:
    path = Path(input_path)
    if not path.exists():
        raise ValidationError(f"Input file not found: {input_path}")
    if not path.is_file():
        raise ValidationError(f"Input path is not a file: {input_path}")
    if path.stat().st_size == 0:
        raise ValidationError(f"Input file is empty: {input_path}")

    try:
        data = pd.read_csv(path)
    except pd.errors.EmptyDataError as exc:
        raise ValidationError("Invalid CSV format: file has no readable data") from exc
    except pd.errors.ParserError as exc:
        raise ValidationError(f"Invalid CSV format: {exc}") from exc

    if data.empty:
        raise ValidationError("Dataset is empty")
    if "close" not in data.columns:
        raise ValidationError("Missing required column: close")

    try:
        data["close"] = pd.to_numeric(data["close"], errors="raise")
    except (TypeError, ValueError) as exc:
        raise ValidationError("Column close must contain numeric values") from exc

    logging.info("Rows loaded: %s", len(data))
    return data


def compute_metrics(data: pd.DataFrame, config: dict, latency_ms: int) -> dict:
    logging.info("Computing rolling mean with window=%s", config["window"])
    rolling_mean = data["close"].rolling(window=config["window"], min_periods=config["window"]).mean()

    valid_rows = rolling_mean.notna()
    if not valid_rows.any():
        raise ValidationError("Not enough rows to compute signal for the configured window")

    logging.info("Generating binary signal from close vs rolling mean")
    signal = (data.loc[valid_rows, "close"] > rolling_mean.loc[valid_rows]).astype(int)
    signal_rate = float(signal.mean())

    metrics = {
        "version": config["version"],
        "rows_processed": int(len(data)),
        "metric": "signal_rate",
        "value": round(signal_rate, 4),
        "latency_ms": latency_ms,
        "seed": config["seed"],
        "status": "success",
    }
    return metrics


def write_metrics(output_path: str, metrics: dict) -> None:
    with Path(output_path).open("w", encoding="utf-8") as file:
        json.dump(metrics, file, indent=2)
        file.write("\n")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run a deterministic MLOps-style signal batch job.")
    parser.add_argument("--input", required=True, help="Path to input CSV data")
    parser.add_argument("--config", required=True, help="Path to YAML config")
    parser.add_argument("--output", required=True, help="Path to output metrics JSON")
    parser.add_argument("--log-file", required=True, help="Path to log file")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    start_time = time.perf_counter()
    setup_logging(args.log_file)
    logging.info("Job start")

    version = "unknown"
    try:
        config = load_config(args.config)
        version = config["version"]
        data = load_dataset(args.input)
        latency_ms = int((time.perf_counter() - start_time) * 1000)
        metrics = compute_metrics(data, config, latency_ms)
        metrics["latency_ms"] = int((time.perf_counter() - start_time) * 1000)
        logging.info("Metrics summary: %s", metrics)
        write_metrics(args.output, metrics)
        logging.info("Job end status=success")
        print(json.dumps(metrics, indent=2))
        return 0
    except Exception as exc:
        metrics = {
            "version": version,
            "status": "error",
            "error_message": str(exc),
        }
        write_metrics(args.output, metrics)
        logging.exception("Job end status=error: %s", exc)
        print(json.dumps(metrics, indent=2))
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
