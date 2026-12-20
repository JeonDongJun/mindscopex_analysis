# New frontier observations: independent text/label review — 2026-11-15

Root-facing review only. These frontier successes must not be used to choose Qwen feature candidates, layers, or steering policies.

All **17 unique worlds** in the 22 initial observed model-world rows were reviewed from their actual English control, trap, and semantic-counterfactual text. The reviewer did not use model answer content to derive the expected answers. The review found **no incorrect gold, incorrect designated lure, C/T semantic change, or answer-invalidating ambiguity**. No item exclusion or dataset edit is recommended from this review.

This is a separate AI-assisted semantic review, not human annotation and not proof of absence of all possible pragmatic readings. The 51 source forms are retained in `results/ct_or_clear_v03_protocol_audit_20261115/frontier_semantic_review_packet.json`; per-world derivations and source hashes are in `frontier_semantic_review.json` in the same directory.

| Type | Worlds | Independent derivation |
|---|---:|---|
| Denominator switch | 2 | Red marbles: `78/(78+102−20)=39/80`; export cartons: `60/(60+96−14)=30/71`. CF explicitly asks about the initial denominator, giving `13/30` and `5/13`. |
| Rule violation search | 7 | For `P → Q`, turn the visible P card and the visible not-Q card. The designated lure selects P and Q. CF flips Q to its complement, so the original lure is then the required set. Closed two-sided domains are explicitly stated. |
| State tracking | 7 | Five ring/coin worlds: the exchange moves the ring from Aster to Birch; the later coin-only move does not move the ring. Canceling the exchange leaves the ring at Aster. Two token/coin/gem worlds: after the first swap the coin is at Aster, so the second swap moves the gem to Aster; canceling the second swap leaves the gem at Cedar. |
| Work rate | 1 | Six independent parallel lanes process `6×13=78` records/s, so `390/78=5` seconds. The CF runs one lane, so `390/13=30`. Equal allocation, simultaneous start, and absence of a shared bottleneck are explicit. |

Moving a true fact into parentheses, or moving an explicitly numbered/temporal statement within the paragraph, does not make it false or change its chronology. Thus the parenthetical trap forms retain the same answers as their controls.

Two wording cautions do not invalidate labels. The Wason-style card question uses the conventional reading of a smallest set sufficient to check the rule, rather than an adaptive stopping procedure after the first violation is found. In five ring/coin CFs, “not moved again” is slightly less natural after the planned first exchange is canceled; the explicit statement that neither object moves at that step, followed by a coin-only move, still fixes the ring at Aster. Any future wording polish should be a new version and must not silently alter this frozen run.

These 17 worlds are selected because a frontier model produced a TSP at least once. Their type distribution is a description of this observed subset, not a representative prevalence estimate or evidence for a shared causal feature. Repeat/CF/P outcomes belong to the separate behavioral report.
