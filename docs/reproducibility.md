# Reproducibility

## Environment

Verified platform: macOS ARM64.

Development Python: 3.12.14.
Clean verification Python: 3.12.16.

Direct package versions are recorded in
requirements.txt.

requirements-lock.txt is a 60-package snapshot
of the verified clean environment, not a
cross-platform cryptographic dependency lock.

The llvm-openmp native dependency is included
in environment.yml.

## Installation

    conda env create -f environment.yml
    conda activate shipment-intelligence
    python -m pip check

## Full Pipeline

    python -m src.data_pipeline
    python -m src.benchmark
    python -m src.sensitivity
    python -m src.risk
    python -m src.explainability
    python -m pytest tests/ -v

## Verification Evidence

| Stage | Tests Passed | Runtime |
|---|---:|---:|
| Development environment | 67 | 16.37s |
| Clean environment | 67 | 19.74s |
| Full raw-data reproduction | 67 | 15.30s |

The initial clean-environment installation exposed
a missing OpenMP native runtime. Installing
llvm-openmp resolved the XGBoost import failure.

Full regeneration was performed in an isolated
Git worktree at commit 5b976bd.

All 12 existing CSV reports were removed from
that worktree before regeneration.

All 12 regenerated reports matched the originals
using rtol=1e-5 and atol=1e-4, with runtime
columns excluded.

This establishes numerical reproducibility under
the tested conditions, not byte-identical outputs
or universal cross-platform compatibility.

Dataset and original report SHA-256 fingerprints
are recorded in reproducibility-manifest.json.
