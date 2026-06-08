# MLOps Task 0 Technical Assessment

Minimal deterministic batch job that reads OHLCV data, computes a rolling mean over `close`, generates a binary trading-style signal, and writes machine-readable metrics plus a detailed log.

## Files

- `run.py` - CLI batch job
- `config.yaml` - deterministic job configuration
- `data.csv` - 10,000-row OHLCV input dataset
- `requirements.txt` - Python dependencies
- `Dockerfile` - one-command containerized run
- `metrics.json` - sample successful metrics output
- `run.log` - sample successful run log

## Local Run

```bash
pip install -r requirements.txt
python run.py --input data.csv --config config.yaml --output metrics.json --log-file run.log
```

## Docker Run

```bash
docker build -t mlops-task .
docker run --rm mlops-task
```

The container prints the final metrics JSON to stdout and writes `metrics.json` and `run.log` inside the container working directory.

## Example Metrics

```json
{
  "version": "v1",
  "rows_processed": 10000,
  "metric": "signal_rate",
  "value": 0.4991,
  "latency_ms": 15,
  "seed": 42,
  "status": "success"
}
```

## Notes

The rolling mean uses `window` from `config.yaml` with `min_periods=window`. The first `window - 1` rows have no complete rolling window, so they are excluded from signal-rate computation while still counting toward `rows_processed`.

Validation errors still produce a `metrics.json` file with `status: "error"` and a descriptive `error_message`.
