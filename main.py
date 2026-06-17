"""omega-demo: a small, fully deterministic numerical compute job.

This is the authoritative example workload for the Omega AI HPC runnable demo
(F09). It is intentionally tiny, GPU-free, and self-contained: it requires no
input files, no secrets, and no network access. Given the same code and the
pinned numpy (i.e. inside the published container image) it produces
byte-identical stdout and an identical ``result.json`` on every run, which is
what lets the demo assert a real, reproducible output artifact.

What it computes
----------------
A fixed pseudo-random matrix is built from a hard-coded seed, then three real
linear-algebra quantities are derived from it:

* the singular values (via SVD),
* the eigenvalues of the symmetric Gram matrix ``A.T @ A`` (the squared singular
  values, surfaced independently as a cross-check), and
* a handful of scalar summaries (Frobenius norm, condition number, rank).

The values are printed as a human-readable summary and also written to a
``result.json`` artifact alongside reproducibility metadata.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import numpy as np

# --- Deterministic problem definition -------------------------------------
# Everything below is fixed. Changing any of these constants changes the
# output, so they double as the "version" of the demo computation.
SEED: int = 20260617
MATRIX_ROWS: int = 8
MATRIX_COLS: int = 6
# Number of decimal places used for every emitted float. Rounding before
# serialisation guarantees the JSON and stdout are stable across platforms
# and BLAS backends (which can differ in the last ULP).
DECIMALS: int = 10

RESULT_PATH = Path(__file__).resolve().parent / "result.json"


def build_matrix(seed: int, rows: int, cols: int) -> np.ndarray:
    """Return a deterministic ``rows x cols`` matrix from a fixed seed."""
    rng = np.random.default_rng(seed)
    # Standard normal entries: a representative dense, full-rank matrix.
    return rng.standard_normal((rows, cols))


def compute(matrix: np.ndarray) -> dict[str, Any]:
    """Derive the numerical results from ``matrix``.

    Returns a JSON-serialisable dict of rounded scalars and vectors so the
    output is reproducible regardless of the underlying BLAS implementation.
    """
    # Singular values (descending). The primary computed result.
    singular_values = np.linalg.svd(matrix, compute_uv=False)

    # Eigenvalues of the symmetric Gram matrix A^T @ A (cols x cols). For a real
    # matrix its eigenvalues equal the squared singular values; we compute them
    # via a separate routine (eigvalsh) as an independent cross-check of the SVD.
    # Using A^T @ A (the smaller Gram matrix) keeps it square at the singular
    # count so the two vectors align element-for-element.
    gram = matrix.T @ matrix
    eigenvalues = np.linalg.eigvalsh(gram)  # ascending
    eigenvalues = eigenvalues[::-1]  # descending, to align with singular order
    # Clamp tiny negative round-off so squared-singular comparison is clean.
    eigenvalues = np.clip(eigenvalues, 0.0, None)

    frobenius_norm = float(np.linalg.norm(matrix, ord="fro"))
    condition_number = float(np.linalg.cond(matrix))
    rank = int(np.linalg.matrix_rank(matrix))

    def _round_vec(values: np.ndarray) -> list[float]:
        return [round(float(v), DECIMALS) for v in values]

    return {
        "singular_values": _round_vec(singular_values),
        "gram_eigenvalues": _round_vec(eigenvalues),
        "frobenius_norm": round(frobenius_norm, DECIMALS),
        "condition_number": round(condition_number, DECIMALS),
        "matrix_rank": rank,
        # Max absolute gap between singular_values**2 and the Gram eigenvalues:
        # a near-zero residual confirms the two independent routines agree.
        "svd_eig_residual": round(
            float(np.max(np.abs(singular_values**2 - eigenvalues))), DECIMALS
        ),
    }


def build_result() -> dict[str, Any]:
    """Build the full result document, including reproducibility metadata."""
    matrix = build_matrix(SEED, MATRIX_ROWS, MATRIX_COLS)
    results = compute(matrix)
    return {
        "job": "omega-demo",
        "description": "Deterministic SVD/eigenvalue numerical job",
        "metadata": {
            "seed": SEED,
            "matrix_shape": [MATRIX_ROWS, MATRIX_COLS],
            "decimals": DECIMALS,
            # numpy is the math-relevant dependency; pinned in the image. The
            # Python patch version is deliberately NOT recorded so the artifact
            # stays byte-identical across the host and the pinned container.
            "numpy_version": np.__version__,
        },
        "results": results,
    }


def format_summary(result: dict[str, Any]) -> str:
    """Render a stable, human-readable summary of ``result`` for stdout."""
    meta = result["metadata"]
    res = result["results"]
    lines = [
        "omega-demo :: deterministic numerical job",
        "-----------------------------------------",
        f"seed              : {meta['seed']}",
        f"matrix shape      : {meta['matrix_shape'][0]} x {meta['matrix_shape'][1]}",
        f"numpy version     : {meta['numpy_version']}",
        "",
        "singular values   : "
        + ", ".join(f"{v:.{DECIMALS}f}" for v in res["singular_values"]),
        "gram eigenvalues  : "
        + ", ".join(f"{v:.{DECIMALS}f}" for v in res["gram_eigenvalues"]),
        f"frobenius norm    : {res['frobenius_norm']:.{DECIMALS}f}",
        f"condition number  : {res['condition_number']:.{DECIMALS}f}",
        f"matrix rank       : {res['matrix_rank']}",
        f"svd/eig residual  : {res['svd_eig_residual']:.{DECIMALS}f}",
        "",
        f"wrote artifact    : {RESULT_PATH.name}",
    ]
    return "\n".join(lines)


def main() -> int:
    result = build_result()
    # Deterministic, sorted JSON so the artifact is byte-stable across runs.
    RESULT_PATH.write_text(
        json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(format_summary(result))
    return 0


if __name__ == "__main__":
    sys.exit(main())
