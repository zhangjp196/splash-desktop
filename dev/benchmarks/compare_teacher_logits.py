"""Compare teacher-logits dumps from the same token file and window.

Example: python -m dev.benchmarks.compare_teacher_logits TOKENS 128 16 \
    /tmp/bf16-128.f32 /tmp/int4-128.f32

Both dumps must have the token sidecars written by teacher-logits. The tool
checks their token prefixes against TOKENS; the caller must use the same model.
"""

import argparse
import json
from pathlib import Path

import numpy as np


def compare(tokens_path: Path, end: int, rows: int, reference: Path, candidate: Path) -> dict:
    tokens = np.fromfile(tokens_path, dtype="<u4")
    if rows < 1 or end <= rows or end >= len(tokens):
        raise ValueError("window requires 1 <= ROWS < END < token count")
    for dump in (reference, candidate):
        recorded = np.fromfile(str(dump) + ".tokens.u32", dtype="<u4")
        if not np.array_equal(recorded, tokens[: end + 1]):
            raise ValueError(f"{dump}: token sidecar differs from requested input or window")
    expected = np.fromfile(reference, dtype="<f4")
    actual = np.fromfile(candidate, dtype="<f4")
    count = rows + 1
    if not expected.size or expected.size % count or expected.size != actual.size:
        raise ValueError("dumps must have equal nonempty shapes of ROWS+1 vocabulary rows")
    expected = expected.reshape(count, -1).astype(np.float64)
    actual = actual.reshape(count, -1).astype(np.float64)
    if not np.isfinite(expected).all() or not np.isfinite(actual).all():
        raise ValueError("logits must be finite")
    following = tokens[end - rows : end + 1].astype(np.int64)
    if (following >= expected.shape[1]).any():
        raise ValueError("continuation token outside vocabulary")

    def log_softmax(values):
        shifted = values - values.max(axis=1, keepdims=True)
        return shifted - np.log(np.exp(shifted).sum(axis=1, keepdims=True))

    p, q = log_softmax(expected), log_softmax(actual)
    kl = (np.exp(p) * (p - q)).sum(axis=1)
    diff = np.abs(actual - expected)
    nll = p[np.arange(count), following] - q[np.arange(count), following]
    return {
        "positions": list(range(end - rows - 1, end)),
        "rows": count,
        "vocabulary": expected.shape[1],
        "top1_agreement": float(np.mean(expected.argmax(axis=1) == actual.argmax(axis=1))),
        "kl_mean": float(kl.mean()),
        "kl_p99": float(np.percentile(kl, 99)),
        "kl_max": float(kl.max()),
        "kl_per_token": kl.tolist(),
        "absolute_logit_difference_mean": float(diff.mean()),
        "absolute_logit_difference_max": float(diff.max()),
        "nll_change_mean": float(nll.mean()),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("tokens", type=Path)
    parser.add_argument("end", type=int)
    parser.add_argument("rows", type=int)
    parser.add_argument("reference", type=Path)
    parser.add_argument("candidate", type=Path)
    args = parser.parse_args()
    print(json.dumps(compare(args.tokens, args.end, args.rows, args.reference, args.candidate), indent=2))


if __name__ == "__main__":
    main()
