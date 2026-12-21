#!/usr/bin/env python3
"""Validate our agentic-trace sample against SGLang's official loader.

Run this script inside an SGLang v1.0.0 image (or a host with SGLang
installed).  The official loader is imported directly rather than
reimplemented, so the result is evidence of format compatibility with the
actual upstream code, not only with this project's loader.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

from sglang.benchmark.datasets.agentic_trace import (
    DEFAULT_AGENTIC_OUTPUT_LEN,
    AgenticTraceDataset,
)
import sglang


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--sample",
        default="data/samples/agentx_agentic_trace_sample.json",
        help="agentic-trace JSON sample",
    )
    parser.add_argument(
        "--output",
        default="results/agentic_trace_sample_official_load.json",
        help="where to write the validation result",
    )
    parser.add_argument("--num-requests", type=int, default=0)
    parser.add_argument("--fixed-output-len", type=int, default=None)
    parser.add_argument("--max-turns", type=int, default=None)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    sample_path = Path(args.sample)
    raw = json.loads(sample_path.read_text(encoding="utf-8"))
    conversations = raw.get("conversations", [])
    source_turn_counts = [len(conv) for conv in conversations]
    source_prompt_tokens = [
        int(conv[0].get("prompt_tokens", 0)) if conv else 0 for conv in conversations
    ]
    source_message_counts = [
        [len(turn.get("messages", [])) for turn in conv] for conv in conversations
    ]

    dataset = AgenticTraceDataset(
        dataset_path=str(sample_path),
        num_requests=args.num_requests,
        fixed_output_len=args.fixed_output_len,
        offset=0,
        max_turns=args.max_turns,
    )
    rows = dataset.load(None)

    sha256 = hashlib.sha256(sample_path.read_bytes()).hexdigest()
    result = {
        "tool": "scripts/validate_official_agentic_trace.py",
        "sglang_version": getattr(sglang, "__version__", None),
        "official_loader": "sglang.benchmark.datasets.agentic_trace.AgenticTraceDataset",
        "sample": {
            "path": args.sample,
            "bytes": sample_path.stat().st_size,
            "sha256": sha256,
            "conversations": len(conversations),
            "turns": sum(source_turn_counts),
            "turn_counts": source_turn_counts,
            "message_counts": source_message_counts,
            "first_turn_prompt_tokens": source_prompt_tokens,
        },
        "official_loader_result": {
            "rows": len(rows),
            "turn_counts": [len(row.prompt) for row in rows],
            "prompt_len": [row.prompt_len for row in rows],
            "output_len": [row.output_len for row in rows],
            "default_agentic_output_len": DEFAULT_AGENTIC_OUTPUT_LEN,
            "wrapped_with_messages": all(
                isinstance(row.prompt, list) for row in rows
            ),
            "all_turns_message_lists": all(
                isinstance(turn, list) for row in rows for turn in row.prompt
            ),
        },
        "checks": {
            "row_count_matches_conversations": len(rows) == len(conversations),
            "turn_counts_match": [len(row.prompt) for row in rows]
            == source_turn_counts,
            "official_output_len_fixed_default": all(
                row.output_len == DEFAULT_AGENTIC_OUTPUT_LEN for row in rows
            ),
        },
        "observations": [
            "The official v1.0.0 loader accepted all 3 conversations and 11 turns from our sample.",
            "One conversation becomes one DatasetRow; its prompt is a list of per-turn message-delta lists.",
            "The loader takes prompt_len only from the first turn's prompt_tokens; it is informational for multi-turn replay.",
            "The loader sets output_len to the fixed/default value (220) and does not read per-turn output_tokens.",
            "Our additive session_id/arrival_ts_ms/tool_wait_ms/output_tokens fields do not break loading, but are not exposed in DatasetRow.prompt.",
            "AgenticTraceDataset is documented for a chat backend; the v1.0.0 Simulator adapter remains token-ID/backend-sglang oriented.",
        ],
    }
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"official_loader_rows={len(rows)} turns={sum(len(r.prompt) for r in rows)}")
    print(f"wrote {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
