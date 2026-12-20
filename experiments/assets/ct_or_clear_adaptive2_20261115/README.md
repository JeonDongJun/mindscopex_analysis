# Additional wording search on 606 unresolved worlds

The 114 previously qualified worlds are excluded. Their v0.4 dataset remains
byte-identical with SHA256
`07bb08989c5ff1e7433b393a4222bacbea785199618e70cf187c22225fd9a883`.
The original 720-world v0.3 dataset is also read-only.

`candidates_round4.json` contains exactly 606 R4 candidates, their unmodified
source worlds and original controls, source hashes, factual spans, and query
spans. Its SHA256 is
`ba1da67895c19d38ce67dfe6ab3412567b1f8613dae1f3d98099e13a09527827`.

R4 asserts that not even one of the listed source statements is false. This
wide-scope negation is equivalent to asserting all the same statements. The
source query remains final, all source facts occur once, and the only permitted
fact-level wording change is `their definitions above` to
`their definitions stated here`. That location-independent reference does not
change any command definition. The source statement `The rule is: ...` continues
to define a rule, not to claim universal compliance with it.

`generation_audit_round4.json` records 606 questions and 1,656 factual spans.
`semantic_review_round4.json` supplies one representative per remaining context,
71 representatives. The independent audit must examine semantics before calls.

R1/R2/R3 were actually queried in the previous campaign. The original unused
`not false` draft was not queried. R4/R5/R6 are at most three additional edits
authorized by the new request. R5 and R6 must follow actual preceding-round
feedback and be frozen in separate files before their calls. Do not overwrite
this bank to change text after observations.

Candidates are development proposals, not positive evidence. Only an observed
same-model fresh correct-control / predesignated-lure pair qualifies as TSP.
One observed pair and fixed repeated stability remain separate fields. No world
in this search is an untouched holdout. Actual API provenance and costs are
owned by the execution runner, not this generator.

See `docs/ct_or_clear_adaptive2_design_20261115.md` for the design and limitations.

## R5 after observed R4 feedback

`candidates_round5.json` contains 593 worlds, excluding all 13 newly qualified
R4 worlds. SHA256:
`86d203a79e5ac3c78f20f8554d91f567a073a5721cae6717c079988a1e49381e`.
`round4_boundary_for_round5.json` preserves completed R4 trap/control evidence
hashes and the excluded 13 IDs. `round4_feedback_for_round5.json` freezes the
actual model/type representative outputs used to design this next candidate.

R5 applies double negation to a background conjunction, then asserts a detail
outside that scope. The query stays final. In category binding, the predesignated
lure entity's explicit assignment is the outer detail while the gold assignment
remains in the background. Both assignments retain their source contents. The
original `cue_fact_index` remains source metadata; `surface_salient_fact_index`
identifies the actual R5 outer detail. Other families use their original cue.

`generation_audit_round5.json` covers 593 questions and 1,619 factual spans;
`semantic_review_round5.json` covers 71 remaining contexts. The original R4
generator and bank are unchanged. R5 passed independent semantic QA before use.

## R6 after observed R5 feedback

`candidates_round6.json` contains the remaining 587 worlds, excluding all 19
newly qualified R4/R5 worlds. Its SHA256 is
`8e8985c0abea20e8b3859e0692b96f2d9d89ef302a018f467e5ee2544f843904`.

R6 moves the complete unchanged query to the front and retains the entire R5
fact account after it. The prior query separator's trailing blank lines are not
part of that account. Every actual source fact, the double-negative background,
and the positive outer detail are unchanged. `query_span` starts at zero; fact
spans follow it. The final prompt token belongs to the outer positive fact,
not the query boundary. This differs from R3's question in the middle.

`round5_boundary_for_round6.json` and `round5_feedback_for_round6.json` freeze the
actual R5 screening/control evidence and the 19 excluded IDs. The R5 and R4 banks
remain unchanged. `generation_audit_round6.json` covers 587 questions and 1,605
facts, and `semantic_review_round6.json` covers 70 remaining contexts. The new
R6 bank passed independent QA before model calls. Actual R6 responses and TSP
outcomes belong to the separate execution evidence. R6 is the final extra edit;
there is no R7 search in this campaign.
