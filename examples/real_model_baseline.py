"""Run the specialist baseline with an injected real tool-calling chat model."""

import argparse
import asyncio
import json
from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from langchain_core.language_models import BaseChatModel

from agentchaos import (
    MLflowEvaluationTracker,
    MLflowTrackingConfig,
    RepositoryAnalyzer,
    SpecialistEvaluationHarness,
    create_llm_specialist_workers,
)
from agentchaos.specialist_evaluation import EvaluationTracker, SpecialistEvaluationRun
from agentchaos.specialist_worker import OutputStrategy

PROJECT_ROOT = Path(__file__).resolve().parents[1]
EVALUATION_ROOT = PROJECT_ROOT / "evaluation"
CORPUS_MANIFEST = EVALUATION_ROOT / "corpus.json"
DEFAULT_SMOKE_FIXTURE = "security-shell"
ROLES = ("security", "reliability", "architecture", "performance")


@dataclass(frozen=True, slots=True)
class CorpusFixture:
    fixture_id: str
    repository_path: Path


def load_corpus(path: Path = CORPUS_MANIFEST) -> tuple[CorpusFixture, ...]:
    """Load only repository locations; ground truth is intentionally separate."""
    decoded = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(decoded, dict) or set(decoded) != {"repositories"}:
        raise ValueError("corpus manifest must contain only repositories")
    entries = decoded["repositories"]
    if not isinstance(entries, list) or not entries:
        raise ValueError("corpus manifest must contain repositories")
    repository_root = (path.parent / "repositories").resolve()
    fixtures: list[CorpusFixture] = []
    fixture_ids: set[str] = set()
    for entry in entries:
        if not isinstance(entry, dict) or set(entry) != {"id", "path"}:
            raise ValueError("each corpus repository requires only id and path")
        fixture_id = entry["id"]
        if (
            not isinstance(fixture_id, str)
            or not fixture_id
            or fixture_id in fixture_ids
        ):
            raise ValueError("corpus repository IDs must be unique non-empty strings")
        repository_path = (path.parent / entry["path"]).resolve()
        if not repository_path.is_relative_to(repository_root):
            raise ValueError("corpus repository path escapes the repository directory")
        fixtures.append(CorpusFixture(fixture_id, repository_path))
        fixture_ids.add(fixture_id)
    return tuple(fixtures)


def _serialize_run(run: SpecialistEvaluationRun) -> dict[str, Any]:
    measurements = {item.role: item for item in run.measurements}
    return {
        "fixture_id": run.repository_id,
        "tracking_run_id": run.tracking_run_id,
        "latency_seconds": run.duration_seconds,
        "workers": [
            {
                "task_id": result.task_id,
                "role": result.role,
                "outcome": result.outcome,
                "error_type": result.error_type,
                "observations": list(result.observations),
                "latency_seconds": measurements[result.role].duration_seconds,
                "usage": {
                    "model_calls": measurements[result.role].model_calls,
                    "tool_calls": measurements[result.role].tool_calls,
                    "input_tokens": measurements[result.role].input_tokens,
                    "output_tokens": measurements[result.role].output_tokens,
                    "total_tokens": measurements[result.role].total_tokens,
                },
                "candidate_findings": [
                    asdict(finding) for finding in result.candidate_findings
                ],
            }
            for result in run.results
        ],
    }


async def run_baseline(
    model: BaseChatModel,
    *,
    fixture_ids: Sequence[str] | None = None,
    concurrency: int = 1,
    model_identifier: str = "injected-model",
    model_configuration: Mapping[str, str | int | float | bool] | None = None,
    max_tool_calls: int = 6,
    max_model_calls: int = 8,
    max_files: int = 100,
    max_source_lines: int = 80,
    max_matches: int = 25,
    output_strategy: OutputStrategy = "tool-structured",
    tracker_factory: Callable[[str], EvaluationTracker] | None = None,
    corpus_path: Path = CORPUS_MANIFEST,
) -> dict[str, Any]:
    """Evaluate selected fixtures without reading or calculating ground truth."""
    if concurrency < 1:
        raise ValueError("concurrency must be positive")
    if tracker_factory is not None and concurrency != 1:
        raise ValueError("MLflow tracking currently requires concurrency=1")
    corpus = load_corpus(corpus_path)
    by_id = {fixture.fixture_id: fixture for fixture in corpus}
    selected_ids = list(fixture_ids or (DEFAULT_SMOKE_FIXTURE,))
    unknown = [fixture_id for fixture_id in selected_ids if fixture_id not in by_id]
    if unknown:
        raise ValueError(f"unknown corpus fixture: {unknown[0]}")
    if len(set(selected_ids)) != len(selected_ids):
        raise ValueError("fixture IDs must be unique")

    workers = create_llm_specialist_workers(
        security_model=model,
        reliability_model=model,
        architecture_model=model,
        performance_model=model,
        max_tool_calls=max_tool_calls,
        max_model_calls=max_model_calls,
        max_files=max_files,
        max_source_lines=max_source_lines,
        max_matches=max_matches,
        output_strategy=output_strategy,
    )
    semaphore = asyncio.Semaphore(concurrency)

    async def evaluate(fixture_id: str) -> dict[str, Any]:
        fixture = by_id[fixture_id]
        async with semaphore:
            tracker = tracker_factory(fixture_id) if tracker_factory else None
            run = await SpecialistEvaluationHarness(workers, tracker=tracker).arun(
                fixture.fixture_id,
                RepositoryAnalyzer(fixture.repository_path),
            )
            return _serialize_run(run)

    repositories = await asyncio.gather(*(evaluate(item) for item in selected_ids))
    return {
        "schema_version": 1,
        "model_identifier": model_identifier,
        "run_configuration": {
            **dict(model_configuration or {}),
            "concurrency": concurrency,
            "max_tool_calls": max_tool_calls,
            "max_model_calls": max_model_calls,
            "max_files": max_files,
            "max_source_lines": max_source_lines,
            "max_matches": max_matches,
            "output_strategy": output_strategy,
        },
        "ground_truth_included": False,
        "repositories": repositories,
    }


def save_results(results: Mapping[str, Any], output: Path) -> None:
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(
        json.dumps(results, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    selection = parser.add_mutually_exclusive_group()
    selection.add_argument("--fixture", default=DEFAULT_SMOKE_FIXTURE)
    selection.add_argument("--all", action="store_true", dest="run_all")
    parser.add_argument("--model", required=True)
    parser.add_argument("--output", type=Path, default=Path("baseline-results.json"))
    parser.add_argument("--concurrency", type=int, default=1)
    parser.add_argument("--temperature", type=float, default=0)
    parser.add_argument("--request-timeout", type=float, default=120)
    parser.add_argument("--max-retries", type=int, default=2)
    parser.add_argument("--max-output-tokens", type=int, default=2048)
    parser.add_argument(
        "--max-tool-calls",
        type=int,
        default=6,
        help="Maximum repository inspection calls; structured finalization is separate.",
    )
    parser.add_argument("--max-model-calls", type=int, default=8)
    parser.add_argument("--max-files", type=int, default=100)
    parser.add_argument("--max-source-lines", type=int, default=80)
    parser.add_argument("--max-matches", type=int, default=25)
    parser.add_argument(
        "--output-strategy",
        choices=("legacy-json", "tool-structured"),
        default="tool-structured",
    )
    parser.add_argument("--prompt-version", default="specialists-v1")
    parser.add_argument("--mlflow-tracking-uri")
    parser.add_argument("--mlflow-experiment", default="agentchaos-baseline")
    parser.add_argument("--mlflow-artifact-location")
    return parser


def _gemini_model(args: argparse.Namespace) -> BaseChatModel:
    try:
        from dotenv import load_dotenv
        from langchain_google_genai import ChatGoogleGenerativeAI
    except ImportError as exception:
        raise RuntimeError(
            "Gemini baseline requires: uv sync --extra gemini"
        ) from exception
    load_dotenv(PROJECT_ROOT / ".env")
    return ChatGoogleGenerativeAI(
        model=args.model,
        temperature=args.temperature,
        timeout=args.request_timeout,
        max_retries=args.max_retries,
        max_output_tokens=args.max_output_tokens,
    )


async def _main_async(args: argparse.Namespace) -> dict[str, Any]:
    corpus = load_corpus()
    fixture_ids = (
        [fixture.fixture_id for fixture in corpus] if args.run_all else [args.fixture]
    )
    model_configuration = {
        "temperature": args.temperature,
        "request_timeout": args.request_timeout,
        "max_retries": args.max_retries,
        "max_output_tokens": args.max_output_tokens,
    }
    tracker_factory: Callable[[str], EvaluationTracker] | None = None
    if args.mlflow_tracking_uri:
        if args.concurrency != 1:
            raise ValueError("MLflow tracking currently requires --concurrency 1")

        def tracker_factory(fixture_id: str) -> EvaluationTracker:
            return MLflowEvaluationTracker(
                MLflowTrackingConfig(
                    tracking_uri=args.mlflow_tracking_uri,
                    experiment_name=args.mlflow_experiment,
                    artifact_location=args.mlflow_artifact_location,
                    model_identifiers={role: args.model for role in ROLES},
                    prompt_version=args.prompt_version,
                    run_name=f"{fixture_id}-{args.model}",
                    run_configuration={
                        **model_configuration,
                        "max_tool_calls": args.max_tool_calls,
                        "max_model_calls": args.max_model_calls,
                    },
                )
            )

    model = _gemini_model(args)
    try:
        return await run_baseline(
            model,
            fixture_ids=fixture_ids,
            concurrency=args.concurrency,
            model_identifier=args.model,
            model_configuration=model_configuration,
            max_tool_calls=args.max_tool_calls,
            max_model_calls=args.max_model_calls,
            max_files=args.max_files,
            max_source_lines=args.max_source_lines,
            max_matches=args.max_matches,
            output_strategy=args.output_strategy,
            tracker_factory=tracker_factory,
        )
    finally:
        close = getattr(model, "aclose", None)
        if close is not None:
            await close()


def main(argv: Sequence[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    try:
        results = asyncio.run(_main_async(args))
        save_results(results, args.output)
    except Exception as exception:
        print(f"error: evaluation failed ({type(exception).__name__})")
        return 2
    findings = sum(
        len(worker["candidate_findings"])
        for repository in results["repositories"]
        for worker in repository["workers"]
    )
    print(
        f"evaluated={len(results['repositories'])} "
        f"candidate_findings={findings} output={args.output}"
    )
    print("precision/recall not calculated; manual matching is required")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
