# Contributing

Thanks for your interest in helgat. It is experimental research software, so issues and pull requests are welcome, especially:

- **Benchmarks:** recordings with a human GAT 2 transcription that may be shared, or comparisons of helgat's output with your own transcriptions.
- **Accuracy:** focus accents and final pitch are the weakest parts (see `METHOD.md` §9).
- **Platforms:** reports from Linux and macOS.

## Ground rules

- Run `python -m pytest` before opening a pull request. The tests need the models (about 1.35 GB, downloaded on first use).
- If a change alters the engine (thresholds, weights, rules, measurements), update `METHOD.md` in the same pull request: every number there must match the code.
- Expected transcripts in the tests are regression values. If a change improves the output, update them and say why in the pull request.
- Only add test audio that may be redistributed (public domain, CC0 or CC BY), and credit it in `tests/data/CREDITS.md`.
- Contributions are licensed under AGPL-3.0-or-later, like the rest of the project.
