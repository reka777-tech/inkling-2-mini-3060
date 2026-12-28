# Audit

The article was reviewed by an external model — «Luna» (through a local router,
`audit_luna.py`, model `luna`), in five rounds while the text was rewritten around the goal:

- `factsheet.md` — the source numbers (from the reports) that the reviewer was given;
- `luna_goal_1.md` … `luna_goal_5.md` — the reviewer's findings and verdicts, round by round.

Rounds 1–5 verdict: "fit to publish with edits". What was fixed after each round: numbers and
configuration attribution, softened over-claims (capacity limit, transfer, refusals, the loop),
the LoRA/abliteration boundary, latency wording, removal of internal vocabulary.

Before the rewrite the article was also reviewed by `z-ai/glm-5.3-flash` (one pass, $0.0039):
`answer_glm53flash.md`.

On 28.12 a change was reviewed in the same way (one pass of `z-ai/glm-5.3-flash` over the diff,
$0.0029): the Reader product case removed, the LoRA task kept with the smaller-bases caveat, the
LoRA-on-Inkling plan added. Verdict: "fit to publish with edits"; all 14 findings were applied —
`answer_glm53flash_023.md`.
