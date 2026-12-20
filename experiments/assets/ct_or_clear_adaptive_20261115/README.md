# CT-OR Clear adaptive wording development

The source CT-OR Clear v0.3.0-dev bank is read-only and retains SHA256
`07e241427bd467cae8f2c0047643cfc51cf427e1e57757ca9de07ab0fbf05f93`.

`candidates.json` is the preserved initial draft bank: 720 source worlds × three
trap wording revisions. Its SHA256 is
`a8c9e1aa64d048e1a5dac2cbff6fda1a77b7112d487ff9b047c01a71a6ceacc2`.
This bank supplies revision 1; the other revisions were drafts. Do not overwrite
it to silently alter text after API observations.

`candidates_round2.json` supersedes the **unqueried** original revision-2 drafts
after inspecting revision-1 feedback. It holds 720 revision-2 candidates only.
It uses center embedding between the cue subject and main predicate, retains the
source query at the end, and records a discontinuous cue atom in two fragments.
Its SHA256 is `2c92847189b9177d9c8a166c5ca1b323d2022db54e7eda767caa1432983e8373`.
`round2_draft/round1_feedback.json` preserves the feedback used for this decision.
Other generated files in `round2_draft/` are design and audit material, not extra
unique situations or automatically eligible observations.

`candidates_round3.json` supersedes the unqueried initial revision-3 drafts after
actual revision-2 feedback. All source facts are verbatim; the source query lies
before the final cue fact. This discourse-position intervention has a distinct
analysis tag, a middle `query_span`, and a `prompt_end` that denotes the final
fact rather than the question boundary. Its SHA256 is
`a2caf9b6b3c5aef7c872ff7ab4f5ab708c2387c239afe70bb3f85575901aed68`.
`round2_feedback_for_round3.json` and `round2_response_evidence_for_round3.json`
preserve the feedback and actual correct-response examples behind this change.
This is the third and final wording edit; the initial `not false` draft was
replaced before any revision-3 calls.

`control_rescue_candidates.json` is a separate cohort of eight worlds for which
no original frontier control was correct. It contains eight controls reordered
chronologically and 24 referenced trap drafts, all marked `control_edited=true`.
Fresh valid same-model control correctness is required before testing rescue
traps. Do not merge this cohort into the 694 worlds with a correct original
frontier control. This file's SHA256 is
`e079e53b0b2cbd46254fd0283c32c3cd027f0cc4dfc5a1a5871cc7f772648e96`.

All candidate counts include unqueried material. The actual eligibility,
per-round frozen snapshots, API responses, OFF evidence, qualified TSPs, and
costs live under `results/ct_or_clear_adaptive_20261115/`. Only observed valid
same-model correct-control / designated-trap-answer pairs qualify as TSP.
One observation is distinct from repeated stability. No original v0.3 world is
an untouched holdout in this adaptive study.

See `docs/ct_or_clear_adaptive_design_20261115.md` for transformations, invariant
checks, semantic review requirements, and primary research references.
