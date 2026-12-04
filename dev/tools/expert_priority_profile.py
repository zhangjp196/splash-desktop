"""Builds an expert priority profile from a route trace.

`SPLASH_EXPERT_ROUTE_TRACE=<file>` makes the engine write one JSON line per
expert load: the model's identity, its weights' source identity, the block,
the phase, the rows routed and the experts it routed. `--expert-priority`
(SPLASH_EXPERT_PRIORITY_PROFILE=<file>) then reads the profile this builds
from that trace, which names each block's most-routed experts so a load
claims their slots first.

    python3 dev/tools/expert_priority_profile.py TRACE.jsonl -o profile.json

Run the engine on the workload the profile is meant for, greedy, single
request: the routing of a chat turn, a coding agent's prompt and a long
document differ, and a profile of one is a prior for that one.
"""

import argparse
import json
import sys
from collections import Counter

SCHEMA_VERSION = 3
TRACE_VERSION = 2
DEFAULT_TOP_K = 8
MAX_TOP_K = 64
PHASES = ("prefill", "decode")


def read_trace(path):
    """The trace's events, and the identity every one of them names. A line
    that breaks the format is an error: a half-written one is not silently
    dropped from a profile."""
    events = []
    identity = None
    with open(path, encoding="utf-8") as trace:
        for number, line in enumerate(trace, 1):
            if not line.strip():
                continue
            try:
                event = json.loads(line)
            except ValueError as error:
                raise ValueError(f"{path}:{number}: not a JSON object: {error}") from None
            if not isinstance(event, dict):
                raise ValueError(f"{path}:{number}: not a JSON object")
            if event.get("v") != TRACE_VERSION:
                raise ValueError(f"{path}:{number}: trace version {event.get('v')!r}, expected {TRACE_VERSION}")
            name = event.get("model_identity")
            digest = event.get("weight_manifest_hash")
            if not isinstance(name, str) or not isinstance(digest, str):
                raise ValueError(f"{path}:{number}: the line names no model identity")
            if identity is None:
                identity = (name, digest)
            elif identity != (name, digest):
                raise ValueError(
                    f"{path}:{number}: the trace mixes models, {identity[0]} and {name}"
                )
            block = event.get("block")
            phase = event.get("phase")
            experts = event.get("experts")
            if not isinstance(block, int) or isinstance(block, bool) or block < 0:
                raise ValueError(f"{path}:{number}: invalid block")
            if phase not in PHASES:
                raise ValueError(f"{path}:{number}: invalid phase {phase!r}")
            if not isinstance(experts, list) or not all(
                isinstance(expert, int) and not isinstance(expert, bool) and expert >= 0
                for expert in experts
            ):
                raise ValueError(f"{path}:{number}: invalid experts")
            events.append((block, phase, tuple(experts)))
    if identity is None:
        raise ValueError(f"{path}: the trace holds no event")
    return events, identity


def profile(events, identity, top_k=DEFAULT_TOP_K):
    """The profile of `events`: each block's experts, per phase, by how often
    the trace routed them, the most-routed first. The engine sums the phases
    and keeps its own `top_k` of each block, so no expert a phase routed is
    dropped here."""
    if not 1 <= top_k <= MAX_TOP_K:
        raise ValueError(f"top-k must be in [1, {MAX_TOP_K}]")
    counts = {}
    for block, phase, experts in events:
        block_counts = counts.setdefault(block, {phase: Counter() for phase in PHASES})
        block_counts[phase].update(set(experts))
    groups = []
    for block in sorted(counts):
        for phase in PHASES:
            ranked = sorted(counts[block][phase].items(), key=lambda item: (-item[1], item[0]))
            if not ranked:
                continue
            groups.append(
                {
                    "block": block,
                    "phase": phase,
                    "experts": [{"expert": expert, "loads": loads} for expert, loads in ranked],
                }
            )
    return {
        "schema_version": SCHEMA_VERSION,
        "model_identity": identity[0],
        "weight_manifest_hash": identity[1],
        "groups": groups,
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("trace", metavar="TRACE", help="the JSONL file SPLASH_EXPERT_ROUTE_TRACE wrote")
    parser.add_argument("-o", "--output", required=True, metavar="PROFILE", help="the profile to write")
    parser.add_argument(
        "--top-k",
        type=int,
        default=DEFAULT_TOP_K,
        metavar="N",
        help=f"experts a block keeps, 1 to {MAX_TOP_K} (default: {DEFAULT_TOP_K})",
    )
    args = parser.parse_args(argv)
    try:
        events, identity = read_trace(args.trace)
        document = profile(events, identity, args.top_k)
    except (OSError, ValueError) as error:
        print(f"expert priority profile: {error}", file=sys.stderr)
        return 1
    with open(args.output, "w", encoding="utf-8") as output:
        json.dump(document, output, indent=2, sort_keys=True)
        output.write("\n")
    blocks = {group["block"] for group in document["groups"]}
    print(
        f"expert priority profile: {len(events)} loads, {len(blocks)} blocks, "
        f"{identity[0]} → {args.output}"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
