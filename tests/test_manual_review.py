import json
from pathlib import Path

import pytest

from agentchaos import (
    ReviewArtifactError,
    ReviewIncompleteError,
    calculate_adjudicated_metrics,
    create_review_artifact,
    load_review_artifact,
    save_review_artifact,
)


def _finding(claim: str, *, line: int = 1) -> dict[str, object]:
    return {
        "claim": claim,
        "source_path": "main.py",
        "start_line": line,
        "end_line": line,
        "evidence": f"Evidence for {claim}",
        "uncertainty": "low",
    }


@pytest.fixture
def review_sources(tmp_path: Path) -> dict[str, Path]:
    evaluation = tmp_path / "evaluation"
    repo_a = evaluation / "repositories" / "repo-a"
    repo_b = evaluation / "repositories" / "repo-b"
    repo_a.mkdir(parents=True)
    repo_b.mkdir(parents=True)
    (repo_a / "main.py").write_text("VALUE = 1\n", encoding="utf-8")
    (repo_b / "main.py").write_text("OTHER = 2\n", encoding="utf-8")
    corpus = evaluation / "corpus.json"
    corpus.write_text(
        json.dumps(
            {
                "repositories": [
                    {"id": "repo-a", "path": "repositories/repo-a"},
                    {"id": "repo-b", "path": "repositories/repo-b"},
                ]
            }
        ),
        encoding="utf-8",
    )
    annotations = evaluation / "ground_truth.json"
    annotations.write_text(
        json.dumps(
            {
                "annotations": [
                    {
                        "id": "ann-1",
                        "repository_id": "repo-a",
                        "role": "reliability",
                        "claim": "Reliability annotation",
                        "source_path": "main.py",
                        "start_line": 1,
                        "end_line": 1,
                    },
                    {
                        "id": "ann-2",
                        "repository_id": "repo-a",
                        "role": "security",
                        "claim": "Security annotation",
                        "source_path": "main.py",
                        "start_line": 1,
                        "end_line": 1,
                    },
                    {
                        "id": "ann-3",
                        "repository_id": "repo-b",
                        "role": "performance",
                        "claim": "Missed after worker failure",
                        "source_path": "main.py",
                        "start_line": 1,
                        "end_line": 1,
                    },
                ]
            }
        ),
        encoding="utf-8",
    )
    report = evaluation / "report.json"
    report.write_text(
        json.dumps(
            {
                "model_identifier": "fake-model",
                "run_configuration": {"output_strategy": "tool-structured"},
                "ground_truth_included": False,
                "repositories": [
                    {
                        "fixture_id": "repo-a",
                        "workers": [
                            {
                                "role": "reliability",
                                "outcome": "success",
                                "candidate_findings": [_finding("mapped reliability")],
                            },
                            {
                                "role": "security",
                                "outcome": "success",
                                "candidate_findings": [
                                    _finding("invalid citation", line=99)
                                ],
                            },
                            {
                                "role": "performance",
                                "outcome": "success",
                                "candidate_findings": [_finding("valid new issue")],
                            },
                            {
                                "role": "architecture",
                                "outcome": "success",
                                "candidate_findings": [_finding("duplicate issue")],
                            },
                        ],
                    },
                    {
                        "fixture_id": "repo-b",
                        "workers": [
                            {
                                "role": "performance",
                                "outcome": "expected_failure",
                                "candidate_findings": [],
                            }
                        ],
                    },
                ],
            }
        ),
        encoding="utf-8",
    )
    return {
        "report": report,
        "annotations": annotations,
        "corpus": corpus,
        "review": evaluation / "review.json",
    }


def _create_review(paths: dict[str, Path]) -> dict:
    return create_review_artifact(
        report_path=paths["report"],
        annotations_path=paths["annotations"],
        corpus_path=paths["corpus"],
        output_path=paths["review"],
        proposed_mappings={"cand-001": "ann-1", "cand-002": "ann-2"},
    )


def test_review_generation_preserves_evidence_and_separates_citation_validity(
    review_sources: dict[str, Path],
) -> None:
    review = _create_review(review_sources)

    assert [item["candidate_id"] for item in review["candidates"]] == [
        "cand-001",
        "cand-002",
        "cand-003",
        "cand-004",
    ]
    assert review["candidates"][0]["source_excerpt"] == "VALUE = 1"
    assert review["candidates"][0]["structural_citation_valid"] is True
    assert review["candidates"][1]["structural_citation_valid"] is False
    assert review["candidates"][1]["source_excerpt"] is None
    assert review["candidates"][0]["decision"]["semantic_support"] == "pending"
    assert review["candidates"][2]["decision"]["additional_finding_label"] == (
        "pending"
    )
    assert review["annotations"][2]["worker_completed"] is False


def test_source_hashes_make_review_reproducible(
    review_sources: dict[str, Path],
) -> None:
    review = _create_review(review_sources)
    save_review_artifact(review, review_sources["review"])

    assert load_review_artifact(review_sources["review"]) == review
    review_sources["report"].write_text("{}", encoding="utf-8")
    with pytest.raises(ReviewArtifactError, match="source artifact changed"):
        load_review_artifact(review_sources["review"])


def test_metrics_require_final_human_decisions(
    review_sources: dict[str, Path],
) -> None:
    review = _create_review(review_sources)

    with pytest.raises(ReviewIncompleteError, match="reviewer"):
        calculate_adjudicated_metrics(review)
    review["reviewer"] = {
        "name": "Human Reviewer",
        "reviewed_at": "2030-01-02T03:04:05Z",
    }
    review["candidates"][3]["decision"] = {
        "semantic_support": "unresolved",
        "mapping_decision": "not_applicable",
        "additional_finding_label": "unresolved",
        "notes": "Needs more evidence",
    }
    with pytest.raises(ReviewIncompleteError, match="semantic evidence"):
        calculate_adjudicated_metrics(review)


def test_finalized_review_calculates_end_to_end_and_conditioned_recall(
    review_sources: dict[str, Path],
) -> None:
    review = _create_review(review_sources)
    review["reviewer"] = {
        "name": "Human Reviewer",
        "reviewed_at": "2030-01-02T03:04:05Z",
    }
    decisions = (
        ("supported", "approved", "not_applicable"),
        ("unsupported", "rejected", "not_applicable"),
        ("supported", "not_applicable", "valid_new_issue"),
        ("supported", "not_applicable", "duplicate"),
    )
    for candidate, (semantic, mapping, additional) in zip(
        review["candidates"], decisions, strict=True
    ):
        candidate["decision"] = {
            "semantic_support": semantic,
            "mapping_decision": mapping,
            "additional_finding_label": additional,
            "notes": "Human decision",
        }

    metrics = calculate_adjudicated_metrics(review)

    assert metrics.candidate_count == 4
    assert metrics.structurally_valid_candidates == 3
    assert metrics.semantically_supported_candidates == 3
    assert metrics.supported_unique_candidates == 2
    assert metrics.approved_mappings == 1
    assert metrics.precision == 0.5
    assert metrics.end_to_end_recall == pytest.approx(1 / 3)
    assert metrics.completion_conditioned_recall == 0.5
    assert metrics.missed_due_to_worker_failure == ("ann-3",)
    assert metrics.missed_with_completed_worker == ("ann-2",)


def test_finalized_decisions_must_be_internally_consistent(
    review_sources: dict[str, Path],
) -> None:
    review = _create_review(review_sources)
    review["reviewer"] = {
        "name": "Human Reviewer",
        "reviewed_at": "2030-01-02T03:04:05Z",
    }
    for candidate in review["candidates"]:
        candidate["decision"] = {
            "semantic_support": "supported",
            "mapping_decision": (
                "approved"
                if candidate["proposed_annotation_id"] is not None
                else "not_applicable"
            ),
            "additional_finding_label": (
                "not_applicable"
                if candidate["proposed_annotation_id"] is not None
                else "valid_new_issue"
            ),
            "notes": "Human decision",
        }

    with pytest.raises(ReviewArtifactError, match="valid citations"):
        calculate_adjudicated_metrics(review)
