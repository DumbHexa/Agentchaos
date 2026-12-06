"""Generate or evaluate the human review for the full Gemini baseline."""

import argparse
import json
from collections.abc import Sequence
from dataclasses import asdict
from pathlib import Path

from agentchaos.manual_review import (
    ReviewArtifactError,
    calculate_adjudicated_metrics,
    create_review_artifact,
    load_review_artifact,
    save_review_artifact,
)

PROJECT_ROOT = Path(__file__).resolve().parents[1]
EVALUATION_ROOT = PROJECT_ROOT / "evaluation"
DEFAULT_REPORT = EVALUATION_ROOT / "gemini-tool-budget-full.json"
DEFAULT_REVIEW = EVALUATION_ROOT / "gemini-tool-budget-full-review.json"
PROPOSED_MAPPINGS = {
    "cand-001": "rel-001",
    "cand-002": "rel-002",
    "cand-003": "sec-001",
    "cand-005": "sec-002",
    "cand-006": "arch-001",
    "cand-008": "arch-002",
    "cand-009": "perf-001",
}


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)
    generate = subparsers.add_parser("generate")
    generate.add_argument("--report", type=Path, default=DEFAULT_REPORT)
    generate.add_argument("--output", type=Path, default=DEFAULT_REVIEW)
    evaluate = subparsers.add_parser("evaluate")
    evaluate.add_argument("--review", type=Path, default=DEFAULT_REVIEW)
    evaluate.add_argument("--output", type=Path, required=True)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    try:
        if args.command == "generate":
            review = create_review_artifact(
                report_path=args.report,
                annotations_path=EVALUATION_ROOT / "ground_truth.json",
                corpus_path=EVALUATION_ROOT / "corpus.json",
                output_path=args.output,
                proposed_mappings=PROPOSED_MAPPINGS,
            )
            save_review_artifact(review, args.output)
            print(f"candidates={len(review['candidates'])} output={args.output}")
            print("human decisions remain pending; no metrics calculated")
            return 0
        review = load_review_artifact(args.review)
        metrics = calculate_adjudicated_metrics(review)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(
            json.dumps(asdict(metrics), indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        print(f"review finalized output={args.output}")
        return 0
    except (OSError, json.JSONDecodeError, ReviewArtifactError) as exception:
        print(f"error: review failed ({type(exception).__name__})")
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
