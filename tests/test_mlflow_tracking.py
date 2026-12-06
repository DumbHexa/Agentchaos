import importlib
import json
from pathlib import Path

import mlflow
import pytest

from agentchaos import (
    CandidateFinding,
    ExpectedWorkerFailure,
    GroundTruthAnnotation,
    MLflowEvaluationTracker,
    MLflowTrackingConfig,
    ManualFindingMatch,
    RepositoryAnalyzer,
    SpecialistEvaluationHarness,
    WorkerOutput,
    calculate_precision_recall,
)


ROLES = ("security", "reliability", "architecture", "performance")


def handlers():
    def handler(role):
        async def run(_task, _repository):
            if role == "architecture":
                raise ExpectedWorkerFailure("expected fixture failure")
            return WorkerOutput(
                candidate_findings=(
                    CandidateFinding(
                        claim=f"Candidate {role} finding",
                        source_path="app.py",
                        start_line=1,
                        end_line=1,
                        evidence="A deliberately omitted artifact field",
                        uncertainty="medium",
                    ),
                ),
                model_calls=2,
                tool_calls=1,
                input_tokens=20,
                output_tokens=10,
                total_tokens=30,
            )

        return run

    return {role: handler(role) for role in ROLES}


@pytest.mark.asyncio
async def test_local_mlflow_tracking_logs_sanitized_run_and_traces(
    tmp_path: Path,
) -> None:
    repository_root = tmp_path / "repository"
    repository_root.mkdir()
    secret_source = "PASSWORD = 'source-secret-must-not-be-logged'\n"
    (repository_root / "app.py").write_text(secret_source, encoding="utf-8")
    tracking_uri = f"sqlite:///{tmp_path / 'mlflow.db'}"
    tracker = MLflowEvaluationTracker(
        MLflowTrackingConfig(
            tracking_uri=tracking_uri,
            experiment_name="agentchaos-local-test",
            artifact_location=(tmp_path / "artifacts").as_uri(),
            model_identifiers={role: f"fake-{role}-v1" for role in ROLES},
            prompt_version="specialists-v1",
            run_name="deterministic-local-evaluation",
            run_configuration={
                "temperature": 0,
                "max_tool_calls": 6,
                "max_output_tokens": 2048,
                "api_token": "configuration-secret-must-not-be-logged",
                "raw_source": secret_source,
                "prompt_text": "sensitive prompt must not be logged",
            },
        )
    )
    harness = SpecialistEvaluationHarness(handlers(), tracker=tracker)

    run = await harness.arun("fixture-security-01", RepositoryAnalyzer(repository_root))
    annotation = GroundTruthAnnotation(
        annotation_id="security-001",
        repository_id="fixture-security-01",
        role="security",
        claim="Known issue",
        source_path="app.py",
        start_line=1,
        end_line=1,
    )
    manual = calculate_precision_recall(
        run,
        (annotation,),
        (ManualFindingMatch("security", 0, "security-001"),),
    )
    harness.log_manual_metrics(run, manual)

    assert run.tracking_run_id is not None
    client = mlflow.MlflowClient(tracking_uri=tracking_uri)
    logged = client.get_run(run.tracking_run_id)
    assert logged.data.tags["agentchaos.fixture_id"] == "fixture-security-01"
    assert logged.data.tags["agentchaos.prompt_version"] == "specialists-v1"
    assert logged.data.params["model.security"] == "fake-security-v1"
    assert logged.data.params["config.temperature"] == "0"
    assert "config.api_token" not in logged.data.params
    assert logged.data.metrics["worker.architecture.failed"] == 1
    assert logged.data.metrics["worker.security.model_calls"] == 2
    assert logged.data.metrics["worker.security.tool_calls"] == 1
    assert logged.data.metrics["worker.security.candidate_findings"] == 1
    assert logged.data.metrics["worker.security.input_tokens"] == 20
    assert logged.data.metrics["worker.security.output_tokens"] == 10
    assert logged.data.metrics["worker.security.total_tokens"] == 30
    assert logged.data.metrics["manual.precision"] == pytest.approx(1 / 3)
    assert logged.data.metrics["manual.recall"] == 1

    download_root = tmp_path / "downloaded"
    summary_path = client.download_artifacts(
        run.tracking_run_id, "evaluation_summary.json", str(download_root)
    )
    summary_text = Path(summary_path).read_text(encoding="utf-8")
    summary = json.loads(summary_text)
    assert summary["fixture_id"] == "fixture-security-01"
    assert summary["run_configuration"] == {
        "temperature": 0,
        "max_tool_calls": 6,
        "max_output_tokens": 2048,
    }
    assert summary["workers"][0]["citations"] == [
        {
            "source_path": "app.py",
            "start_line": 1,
            "end_line": 1,
            "uncertainty": "medium",
        }
    ]
    assert summary["workers"][0]["total_tokens"] == 30
    assert "source-secret-must-not-be-logged" not in summary_text
    assert "configuration-secret-must-not-be-logged" not in summary_text
    assert "sensitive prompt must not be logged" not in summary_text
    assert "Candidate security finding" not in summary_text

    traces = client.search_traces(
        run_id=run.tracking_run_id,
        locations=[logged.info.experiment_id],
    )
    assert len(traces) == 1
    span_names = {span.name for span in traces[0].search_spans()}
    assert span_names == {
        "agentchaos.supervisor",
        "agentchaos.worker.security",
        "agentchaos.worker.reliability",
        "agentchaos.worker.architecture",
        "agentchaos.worker.performance",
    }
    security_span = next(
        span
        for span in traces[0].search_spans()
        if span.name == "agentchaos.worker.security"
    )
    assert security_span.attributes["worker_role"] == "security"
    assert security_span.attributes["model_identifier"] == "fake-security-v1"
    assert security_span.attributes["prompt_version"] == "specialists-v1"


def test_mlflow_configuration_requires_all_worker_model_identifiers() -> None:
    with pytest.raises(ValueError, match="all four worker roles"):
        MLflowTrackingConfig(
            tracking_uri="sqlite:///local.db",
            experiment_name="test",
            model_identifiers={"security": "fake"},
            prompt_version="v1",
        )


def test_mlflow_is_imported_only_when_tracker_is_requested(monkeypatch) -> None:
    real_import = importlib.import_module

    def unavailable(name, package=None):
        if name == "mlflow":
            raise ModuleNotFoundError("mlflow")
        return real_import(name, package)

    monkeypatch.setattr(importlib, "import_module", unavailable)
    config = MLflowTrackingConfig(
        tracking_uri="sqlite:///local.db",
        experiment_name="test",
        model_identifiers={role: f"fake-{role}" for role in ROLES},
        prompt_version="v1",
    )

    with pytest.raises(RuntimeError, match="uv sync --extra mlflow"):
        MLflowEvaluationTracker(config)
