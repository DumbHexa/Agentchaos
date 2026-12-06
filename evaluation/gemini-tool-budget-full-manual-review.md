# Gemini full-baseline manual review

Run artifact: `gemini-tool-budget-full.json`

This review was prepared after agent execution. Ground-truth annotations were not
included in model inputs. Proposed mappings below are not confirmed matches and
are not precision/recall calculations.

## Proposed candidate-to-annotation mappings

| Candidate | Fixture | Worker role | Candidate citation | Proposed annotation | Review basis | Status |
|---|---|---|---|---|---|---|
| cand-001 | reliability-retry | reliability | `main.py:2-7` | `rel-001` | Retry repeats `create_order` without a stable idempotency key; candidate and annotation describe the same duplicate-commit risk. | Pending human confirmation |
| cand-002 | reliability-checkpoint-key | reliability | `main.py:4-6` | `rel-002` | Both identify UUID generation inside a replayed node as an unstable idempotency key. | Pending human confirmation |
| cand-003 | security-shell | security | `main.py:3-5` | `sec-001` | Both identify agent-controlled input reaching `subprocess.run(..., shell=True)`. | Pending human confirmation |
| cand-005 | security-credentials | security | `main.py:4-5` | `sec-002` | Both identify a tool returning the `SERVICE_TOKEN` credential. | Pending human confirmation |
| cand-006 | architecture-loop | architecture | `main.py:4-11` | `arch-001` | Both identify a loop whose worker never sets `done` and has no attempt bound. | Pending human confirmation |
| cand-008 | architecture-state | architecture | `main.py:4-13` | `arch-002` | Both identify parallel list updates without a LangGraph reducer. | Pending human confirmation |
| cand-009 | performance-blocking | performance | `main.py:4-5` | `perf-001` | Both identify synchronous `time.sleep` inside an async function. | Pending human confirmation |

## Additional plausible findings requiring separate review

| Candidate | Fixture | Worker role | Citation | Candidate summary | Why it is separate |
|---|---|---|---|---|---|
| cand-004 | security-shell | performance | `main.py:4-5` | `subprocess.run` has no timeout and may block indefinitely. | No existing performance annotation covers this fixture. It is plausible and must not be automatically counted as a false positive. |
| cand-007 | architecture-loop | performance | `main.py:4-11` | The conditional work loop may run indefinitely. | It overlaps the source of `arch-001` but is a performance-role observation. Existing matching requires the candidate and annotation roles to agree. |

## Existing annotation without a candidate

| Annotation | Fixture | Role | Citation | Run evidence |
|---|---|---|---|---|
| `perf-002` | performance-timeout | performance | `main.py:4-5` | The Performance worker ended with `rejected_call_category=inspection` after 9 inspection attempts, 0 finalization attempts, 9 model calls, and 8,332 available tokens. No candidate was returned. |

## Evidence required before precision/recall

1. A reviewer must confirm or reject every proposed mapping using the cited source
   and full candidate evidence in the run artifact.
2. Confirmed mappings must be recorded explicitly as one-to-one
   `ManualFindingMatch` values with matching worker roles.
3. The two additional plausible findings need an explicit disposition: extend the
   annotation set in a future dataset revision, or leave them unmatched for this
   frozen evaluation. They should not be silently labeled false positives.
4. Choose and document how worker execution failures affect recall. For `perf-002`,
   either count the missing candidate against end-to-end recall or report retrieval
   quality separately from worker-completion coverage.
5. Only after those decisions are recorded can the existing manual matching
   function calculate supported precision and recall.
