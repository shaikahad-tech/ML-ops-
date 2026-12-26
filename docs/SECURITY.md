# Dependency security audit

CI runs `pip-audit` against the locked runtime dependencies in report-only mode. This preserves the project's MLflow 2.x compatibility while keeping known findings visible instead of silently suppressing them.

The current audit reports findings in:

- `filelock` 3.32.7
- `mlflow` 2.22.5
- `pyarrow` 19.0.1
- `pillow` 13.0.0

Several MLflow advisories require MLflow 3.x for remediation, while others have no fixed version listed. Pillow also currently has an advisory without a fixed version. Remediation therefore requires a separate dependency-upgrade and compatibility review; the report-only CI step does not represent those findings as resolved.

Reproduce the audit from the repository root with Python 3.12:

```bash
UV_PYTHON=3.12 uv sync --frozen --extra dev
uv export --frozen --no-dev --no-emit-project --output-file /tmp/mlops-runtime-requirements.txt
uv run --frozen pip-audit --strict -r /tmp/mlops-runtime-requirements.txt
```

`--no-emit-project` is required because an editable local project cannot be hash-installed by `pip-audit`. CI validates pip-audit's strict JSON result: known vulnerabilities are warnings, while malformed output, collection failures, network errors, and other tool failures fail the job.

## Artifact integrity boundary

`SHA256SUMS` detects missing, additional, or modified files after export, but the manifest is stored beside the model and is not a signature. It does not prove signer authenticity or eliminate a verify-then-load time-of-check/time-of-use window. The shipped production path mitigates this by baking the model into an immutable image, mounting the runtime filesystem read-only, and running as a non-root user. If an artifact directory is writable by an untrusted party, use an external signature/root-of-trust check (for example, cosign or sigstore) before loading it; do not treat the local manifest alone as authentication.
