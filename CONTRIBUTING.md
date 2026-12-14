# Contributing

> Written with Claude Code.

Thanks for your interest in Authentic. Bug reports, wrong labels, new site adapters for the extension and fixes are
all welcome.

## Reporting a wrong label

The most useful reports are texts the extension labels wrongly. Open an issue with the **Wrong label** template:
the page, the label you saw, and what you know about how the text was written. Please share only text that is
public or that you have the right to share.

## Setting up

- **Extension:** Node 22 or later. `cd extension && npm ci && npm run build`, then load `extension/dist/` unpacked.
  The dev build can score through a stub server, so you don't need a GPU or the model to work on the UI. See
  [extension/README.md](extension/README.md).
- **Python:** [uv](https://docs.astral.sh/uv/) and Python 3.14: `uv sync`. Training, scoring and the real
  server use MLX, so they need a Mac with Apple silicon; the tests and the stub server run anywhere. See
  [docs/reproducing.md](docs/reproducing.md).

## Checks

```bash
make lint && make test                                   # ruff check, ruff format --check, pytest
cd extension && npm run typecheck && npm test && npm run e2e
```

CI runs the same on every pull request. Python is formatted with `ruff format` (`make format`).

## Pull requests

- Keep a pull request to one change, and say what it changes and why.
- Add or update tests with the change. The extension's adapters are tested on the synthetic pages in
  `extension/fixtures/`; add one there for a new site rather than relying on a live site.
- Update the doc that describes what you changed. [AGENTS.md](AGENTS.md) lists what must stay in step (the server
  schema and the extension's types, the engine and its parity fixtures).
- The extension must not send text anywhere or load remote code.

AI coding agents are welcome. [AGENTS.md](AGENTS.md) has the guidance they (and you) should follow here.

## License

By contributing, you agree that your contributions are licensed under the [Apache License 2.0](LICENSE).
