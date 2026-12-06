# Specialist evaluation corpus

`corpus.json` lists 12 small source-only repositories. Expected findings live in
the separate `ground_truth.json`; repository source is never imported or executed.

The evaluation harness records candidates, citations, elapsed time, and call counts.
Precision and recall require explicit `ManualFindingMatch` values supplied by a human.
No real-model evaluation is included or claimed by the automated test suite.
