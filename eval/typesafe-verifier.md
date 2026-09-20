# A fourth variant: TypeSafe (Jev) as the grey-zone verifier

*Assessed 2026-09-21. Nothing built. Status: waiting on sign-up + a cents-cost test.*

## The problem this would solve

`results.md` ends with a band where the embedding score alone cannot decide — 5% of pairs
on headline+body, 15–23% on the cheaper variants — and the plan sends those pairs to a
**Gemini Flash verifier**. Gemini's free tier is 20 requests per day. With an ingest run
every two hours and dozens of new articles per run, the verifier queue would exceed that
quota within a day, and every request spent verifying is one not available for embeddings
and event titles. The verifier is the pipeline's hidden bottleneck.

## What Jev is

TypeSafe AI's model **Jev** answers narrow typed questions — yes/no (`Noul`), pick-one
(`Choice`), rate-on-a-scale (`Score`) — with a confidence number. It does not write text.
Docs: https://docs.typesafe.ai. Facts from the live docs on 2026-09-21:

- $0.042 per million input tokens (output free); a pair costs a fraction of a cent.
- 1,200 requests per minute; 32k-token cap per request (a pair of articles fits).
- No free tier mentioned — sign up at https://console.typesafe.ai, card requirement unknown.
- Georgian is untested: English is its best language, other scripts "handled but not
  equally well; test on your own content".

## Where it fits

1. **The grey-zone verifier.** One question per pair — *"Are these two articles about the
   same real-world event?"* — with the project rule in the instructions: developments
   within one story are separate events (bail requested ≠ bail granted). Confidence below
   a cut-off → leave unlinked (or queue for a human), exactly as PLAN.md §6 intended, but
   without the 20/day ceiling. TypeSafe's own "entity alignment" cookbook is this shape.
2. **Stopping chain-merges.** `results.md` flags the A≈B, B≈C, A≠C risk. Before adding an
   article to an existing event, ask *"does this article belong with these headlines?"* —
   a per-event membership check the threshold cannot do.
3. **Event titles without generating.** Jev can't write a title but can *pick* one:
   *"which of this cluster's headlines names the event most neutrally?"* → copy it as
   `title_ka`. Zero Gemini spend on Georgian titles. `title_en` still needs a translator.

Not a fit: embeddings (Jev has no embedding output — Gemini embeddings stay as the
candidate pre-filter; asking Jev about every pair in a 48-hour window would be ~$2–3/day
and slow) and the leaning labels (manual by design).

## The test — nearly free, the answer key already exists

`labeled_pairs.csv` is exactly the test set needed. Add a fourth variant to
`pipeline/eval_score.py` that asks Jev instead of computing cosine, and compare on the
same 60 pairs against headline+body (F1 0.968). Pass criteria: matches or beats it on the
15 `same` pairs, and is *unsure* on the two pairs the human was unsure about. About 60
requests, well under a cent; roughly 30 minutes. Needs only a TypeSafe key — the article
text is in the local `.cache/` of the machine that ran the measurement.

## Before starting

- Sign up at https://console.typesafe.ai/keys; note whether a card was required.
- Keep the Gemini verifier path as the fallback. TypeSafe is a young company; a core
  pipeline step should not depend on it alone.
