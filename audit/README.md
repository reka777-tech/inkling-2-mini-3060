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

On 31.12–01.01 the cold-first-pass change was reviewed the same way (one pass of
`z-ai/glm-5.3-flash` over the diff plus the underlying report, $0.0022): the cold start mechanism
added to §4.1, §9–§11 RU+EN and `OPEN_QUESTIONS.md`. Verdict: "fit to publish with edits"; all 7
findings were applied (the eviction rate ~1.6 s per ~1.5 GB, not "per GB"; the 179-token case; a
typo; section references; the date; "consistent with" wording in §11; one rounding style) —
`answer_glm53flash_coldstart.md`.

On 01.01 another review in the same manner (one pass of `z-ai/glm-5.3-flash` over the diff,
`data/abl_share.json` and the release card, $0.0015): the share of edited parameters of the
obliterated build measured from the files and added to §6.2, §7, §8, §11 and OPEN_QUESTIONS.
Verdict: "fit to publish with edits"; findings applied (the card is cited as naming only
attention output — not as claiming experts untouched; noise baseline and its assumption; ranges
per zone; "dequantized" instead of "deobfuscated"; F32 wording; the 94% derivation) —
`answer_glm53flash_ablshare.md`.
