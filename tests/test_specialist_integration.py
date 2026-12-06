import asyncio
import json
from pathlib import Path
from typing import Any, Self

import pytest
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from langchain_core.tools import BaseTool
from pydantic import Field

from agentchaos import (
    GroundTruthAnnotation,
    ManualFindingMatch,
    RepositoryAnalyzer,
    RepositoryAuditOrchestrator,
    SpecialistEvaluationHarness,
    calculate_precision_recall,
    create_llm_specialist_workers,
)


class Coordinator:
    def __init__(self) -> None:
        self.started: list[str] = []
        self.completed: list[str] = []
        self.all_started = asyncio.Event()
        self.release = {
            role: asyncio.Event()
            for role in ("security", "reliability", "architecture", "performance")
        }
        self.finished = {role: asyncio.Event() for role in self.release}

    async def wait(self, role: str) -> None:
        self.started.append(role)
        if len(self.started) == 4:
            self.all_started.set()
        await self.release[role].wait()
        self.completed.append(role)
        self.finished[role].set()


class SpecialistModel(BaseChatModel):
    role: str
    responses: list[AIMessage]
    index: int = 0
    coordinator: Any = None
    seen_messages: list[list[BaseMessage]] = Field(default_factory=list)

    @property
    def _llm_type(self) -> str:
        return f"deterministic-{self.role}-specialist"

    def bind_tools(
        self,
        tools: list[dict[str, Any] | type | BaseTool],
        **kwargs: Any,
    ) -> Self:
        return self

    def _next(self, messages: list[BaseMessage]) -> ChatResult:
        self.seen_messages.append(list(messages))
        response = self.responses[self.index]
        self.index += 1
        return ChatResult(generations=[ChatGeneration(message=response)])

    def _generate(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: Any = None,
        **kwargs: Any,
    ) -> ChatResult:
        return self._next(messages)

    async def _agenerate(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: Any = None,
        **kwargs: Any,
    ) -> ChatResult:
        if self.coordinator is not None:
            await self.coordinator.wait(self.role)
        return self._next(messages)


def response(findings: list[dict[str, Any]]) -> AIMessage:
    return AIMessage(
        content="",
        tool_calls=[
            {
                "name": "SpecialistAnalysis",
                "args": {"findings": findings},
                "id": "structured-response",
                "type": "tool_call",
            }
        ],
    )


def list_files_call() -> AIMessage:
    return AIMessage(
        content="",
        tool_calls=[
            {
                "name": "list_python_files",
                "args": {},
                "id": "list-files",
                "type": "tool_call",
            }
        ],
    )


def finding(role: str) -> dict[str, Any]:
    return {
        "claim": f"Candidate {role} risk requires review.",
        "source_path": "app.py",
        "start_line": 1,
        "end_line": 1,
        "evidence": f"The first line is relevant to {role} analysis.",
        "uncertainty": "medium",
    }


def models(
    *, coordinator: Coordinator | None = None, malformed_role: str | None = None
) -> dict[str, SpecialistModel]:
    return {
        role: SpecialistModel(
            role=role,
            responses=[
                AIMessage(content="not-json")
                if role == malformed_role
                else response([finding(role)])
            ],
            coordinator=coordinator,
        )
        for role in ("security", "reliability", "architecture", "performance")
    }


def workers(configured_models: dict[str, SpecialistModel]):
    return create_llm_specialist_workers(
        security_model=configured_models["security"],
        reliability_model=configured_models["reliability"],
        architecture_model=configured_models["architecture"],
        performance_model=configured_models["performance"],
    )


@pytest.fixture
def repository(tmp_path: Path) -> RepositoryAnalyzer:
    (tmp_path / "app.py").write_text("VALUE = 1\n", encoding="utf-8")
    return RepositoryAnalyzer(tmp_path)


@pytest.mark.asyncio
async def test_all_specialists_overlap_remain_isolated_and_aggregate_stably(
    repository: RepositoryAnalyzer,
) -> None:
    coordinator = Coordinator()
    configured_models = models(coordinator=coordinator)
    run = asyncio.create_task(
        RepositoryAuditOrchestrator(workers(configured_models)).arun(repository)
    )

    await asyncio.wait_for(coordinator.all_started.wait(), timeout=2)
    assert not run.done()
    for role in ("performance", "architecture", "reliability", "security"):
        coordinator.release[role].set()
        await asyncio.wait_for(coordinator.finished[role].wait(), timeout=2)

    results = await run
    assert coordinator.completed == [
        "performance",
        "architecture",
        "reliability",
        "security",
    ]
    assert [result.role for result in results] == [
        "security",
        "reliability",
        "architecture",
        "performance",
    ]
    assert all(result.outcome == "success" for result in results)
    assert [result.candidate_findings[0].claim for result in results] == [
        finding(role)["claim"] for role in [result.role for result in results]
    ]
    assert all(result.model_calls == 1 and result.tool_calls == 1 for result in results)
    for role, model in configured_models.items():
        prompt = str(model.seen_messages[0][0].content).lower()
        assert role in prompt or (role == "reliability" and "reliability" in prompt)


@pytest.mark.asyncio
async def test_one_expected_specialist_failure_preserves_sibling_results(
    repository: RepositoryAnalyzer,
) -> None:
    results = await RepositoryAuditOrchestrator(
        workers(models(malformed_role="architecture"))
    ).arun(repository)

    assert [result.outcome for result in results] == [
        "success",
        "success",
        "expected_failure",
        "success",
    ]
    assert results[2].error_message == (
        "architecture model returned invalid structured output"
    )
    assert all(
        len(result.candidate_findings) == 1
        for result in results
        if result.role != "architecture"
    )


@pytest.mark.asyncio
async def test_evaluation_harness_collects_metrics_and_uses_manual_matches(
    repository: RepositoryAnalyzer,
) -> None:
    configured_models = models()
    configured_models["security"].responses = [
        list_files_call(),
        response([finding("security")]),
    ]
    run = await SpecialistEvaluationHarness(workers(configured_models)).arun(
        "sample-repository", repository
    )
    annotation = GroundTruthAnnotation(
        annotation_id="security-001",
        repository_id="sample-repository",
        role="security",
        claim="Known security issue",
        source_path="app.py",
        start_line=1,
        end_line=1,
    )

    metrics = calculate_precision_recall(
        run,
        (annotation,),
        (ManualFindingMatch("security", 0, "security-001"),),
    )

    assert len(run.findings) == 4
    assert run.duration_seconds >= 0
    assert [measurement.role for measurement in run.measurements] == [
        "security",
        "reliability",
        "architecture",
        "performance",
    ]
    assert all(measurement.duration_seconds >= 0 for measurement in run.measurements)
    assert (run.measurements[0].model_calls, run.measurements[0].tool_calls) == (2, 2)
    assert all(
        measurement.model_calls == 1 and measurement.tool_calls == 1
        for measurement in run.measurements[1:]
    )
    assert metrics.true_positives == 1
    assert metrics.precision == 0.25
    assert metrics.recall == 1.0


def test_evaluation_corpus_has_separate_valid_annotations() -> None:
    evaluation_root = Path(__file__).parents[1] / "evaluation"
    corpus = json.loads((evaluation_root / "corpus.json").read_text())
    ground_truth = json.loads((evaluation_root / "ground_truth.json").read_text())

    assert set(corpus) == {"repositories"}
    assert set(ground_truth) == {"annotations"}
    assert len(corpus["repositories"]) == 12
    assert len(ground_truth["annotations"]) == 8
    repository_ids = {item["id"] for item in corpus["repositories"]}
    assert {
        item["repository_id"] for item in ground_truth["annotations"]
    } <= repository_ids
    assert {item["role"] for item in ground_truth["annotations"]} == {
        "security",
        "reliability",
        "architecture",
        "performance",
    }
    annotated_repository_ids = {
        item["repository_id"] for item in ground_truth["annotations"]
    }
    assert len(repository_ids - annotated_repository_ids) == 4
    for item in corpus["repositories"]:
        repository = RepositoryAnalyzer(evaluation_root / item["path"])
        assert repository.list_files() == ("main.py",)
    for annotation in ground_truth["annotations"]:
        repository_path = next(
            item["path"]
            for item in corpus["repositories"]
            if item["id"] == annotation["repository_id"]
        )
        source = RepositoryAnalyzer(evaluation_root / repository_path).read_source(
            annotation["source_path"]
        )
        assert annotation["end_line"] <= len(source.splitlines())
