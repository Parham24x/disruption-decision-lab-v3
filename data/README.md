# Parser evaluation data (synthetic)

- `parser_messages_fa_en.csv` — 120 template messages (60 FA + 60 EN) with
  train/validation/test splits. Template-generated from the same phrasing
  families the rule fallback targets; LLM providers should be evaluated on
  the OOD file and on real operator messages, not only on this file.
- `parser_messages_ood_fa_en.csv` — 40 hand-written out-of-template messages.

Always report **all** splits (see `docs/benchmark-protocol.md`). The
benchmark harness reports overall/train/validation/test/OOD accuracies.
