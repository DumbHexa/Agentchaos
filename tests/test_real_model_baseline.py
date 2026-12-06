import json
from pathlib import Path
from typing import Any, Self

import pytest
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from langchain_core.tools import BaseTool

from examples import real_model_baseline


class DeterministicBaselineModel(BaseChatModel):
    calls: int = 0

    @property
    def _llm_type(self) -> str:
        return "deterministic-baseline-model"

    def bind_tools(
        self,
        tools: list[dict[str, Any] | type | BaseTool],
        **kwargs: Any,
    ) -> Self:
        return self

    def _response(self) -> ChatResult:
        self.calls += 1
        message = AIMessage(
            content="",
            tool_calls=[
                {
                    "name": "SpecialistAnalysis",
                    "args": {
                        "findings": [
                            {
                                "claim": "Candidate requiring manual review.",
                                "source_path": "main.py",
                                "start_line": 1,
                                "end_line": 1,
                                "evidence": "The cited first line requires review.",
                                "uncertainty": "high",
                            }
                        ]
                    },
                    "id": "structured-response",
                    "type": "tool_call",
                }
            ],
            usage_metadata={
                "input_tokens": 10,
                "output_tokens": 5,
                "total_tokens": 15,
            },
        )
        return ChatResult(generations=[ChatGeneration(message=message)])

    def _generate(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: Any = None,
        **kwargs: Any,
    ) -> ChatResult:
        return self._response()

    async def _agenerate(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: Any = None,
        **kwargs: Any,
    ) -> ChatResult:
        return self._response()


class ContentBlockBaselineModel(DeterministicBaselineModel):
    def _response(self) -> ChatResult:
        self.calls += 1
        message = AIMessage(
            content=[
                {
                    "type": "text",
                    "text": json.dumps({"findings": []}),
                }
            ],
            usage_metadata={
                "input_tokens": 10,
                "output_tokens": 5,
                "total_tokens": 15,
            },
        )
        return ChatResult(generations=[ChatGeneration(message=message)])


@pytest.mark.asyncio
async def test_smoke_baseline_records_findings_citations_and_usage(
    tmp_path: Path,
) -> None:
    results = await real_model_baseline.run_baseline(
        DeterministicBaselineModel(),
        fixture_ids=["security-shell"],
        model_identifier="fake-tool-model",
        model_configuration={"temperature": 0},
        max_tool_calls=2,
        max_model_calls=3,
    )
    output = tmp_path / "results.json"
    real_model_baseline.save_results(results, output)

    decoded = json.loads(output.read_text(encoding="utf-8"))
    assert decoded["ground_truth_included"] is False
    assert decoded["model_identifier"] == "fake-tool-model"
    assert decoded["run_configuration"]["max_tool_calls"] == 2
    assert decoded["run_configuration"]["output_strategy"] == "tool-structured"
    assert [item["fixture_id"] for item in decoded["repositories"]] == [
        "security-shell"
    ]
    workers = decoded["repositories"][0]["workers"]
    assert [worker["role"] for worker in workers] == [
        "security",
        "reliability",
        "architecture",
        "performance",
    ]
    assert all(worker["outcome"] == "success" for worker in workers)
    assert all(worker["observations"] for worker in workers)
    assert all(worker["usage"]["total_tokens"] == 15 for worker in workers)
    assert all(
        worker["candidate_findings"][0]["source_path"] == "main.py"
        for worker in workers
    )
    serialized = json.dumps(decoded)
    assert "annotations" not in serialized
    assert "sec-001" not in serialized


@pytest.mark.asyncio
async def test_complete_corpus_preserves_manifest_order_with_concurrency() -> None:
    model = DeterministicBaselineModel()
    fixture_ids = [item.fixture_id for item in real_model_baseline.load_corpus()]

    results = await real_model_baseline.run_baseline(
        model,
        fixture_ids=fixture_ids,
        concurrency=3,
    )

    assert len(results["repositories"]) == 12
    assert [item["fixture_id"] for item in results["repositories"]] == fixture_ids
    assert model.calls == 48


@pytest.mark.asyncio
async def test_baseline_accepts_provider_text_content_blocks() -> None:
    results = await real_model_baseline.run_baseline(
        ContentBlockBaselineModel(),
        fixture_ids=["security-shell"],
        output_strategy="legacy-json",
    )

    assert all(
        worker["outcome"] == "success"
        for worker in results["repositories"][0]["workers"]
    )


def test_command_line_smoke_uses_injected_model_without_real_api(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.setattr(
        real_model_baseline,
        "_gemini_model",
        lambda _args: DeterministicBaselineModel(),
    )
    output = tmp_path / "cli-results.json"

    exit_code = real_model_baseline.main(
        [
            "--model",
            "fake-gemini",
            "--fixture",
            "performance-blocking",
            "--output",
            str(output),
        ]
    )

    assert exit_code == 0
    assert json.loads(output.read_text())["repositories"][0]["fixture_id"] == (
        "performance-blocking"
    )
    assert "precision/recall not calculated" in capsys.readouterr().out


def test_corpus_manifest_rejects_ground_truth_fields(tmp_path: Path) -> None:
    manifest = tmp_path / "corpus.json"
    manifest.write_text(
        json.dumps(
            {
                "repositories": [],
                "annotations": [{"claim": "must not be loaded"}],
            }
        ),
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="only repositories"):
        real_model_baseline.load_corpus(manifest)


def test_command_line_reports_provider_failure_without_traceback(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    class FailingModel(DeterministicBaselineModel):
        async def _agenerate(self, *args, **kwargs):
            raise PermissionError("provider response may contain sensitive metadata")

    monkeypatch.setattr(
        real_model_baseline, "_gemini_model", lambda _args: FailingModel()
    )
    output = tmp_path / "must-not-exist.json"

    exit_code = real_model_baseline.main(
        ["--model", "fake-gemini", "--output", str(output)]
    )

    captured = capsys.readouterr()
    assert exit_code == 2
    assert captured.out == "error: evaluation failed (PermissionError)\n"
    assert "sensitive metadata" not in captured.out
    assert not output.exists()
