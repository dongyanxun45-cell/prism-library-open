# Prism Library

**Traceable, adaptive learning from your own PDFs.**

Prism Library is a local-first learning application that turns user-provided PDF documents into a searchable, evidence-linked study environment. Answers can point back to exact PDF pages, while an adaptive learning agent records assessable learning events, proposes next steps, and provides staged hints before revealing an explanation.

> This is the public competition edition. It contains the real retrieval, citation, learning-profile, path-planning, quiz, and scaffolded-hint implementation demonstrated in the project video. It contains no API credentials, private databases, personal learning records, or third-party textbooks.

## Why it exists

A fluent AI answer is not automatically a trustworthy answer, and a chat history is not the same as a learner model. Prism Library addresses both problems:

- **Traceability:** answers and exercises link back to source passages and physical PDF pages.
- **Adaptive learning:** only assessable events update mastery; asking a question alone is not treated as failure.
- **Scaffolded practice:** learners receive a directional hint, then a stronger conceptual hint, before the final explanation.
- **Local-first data:** books, indexes, settings, and learning records remain in a user-selected local data directory by default.

## Architecture

```text
PDF import → page-aware chunks → SQLite FTS5 / optional vectors
                                   ↓
Retrieval → evidence preparation → code-level citation validation
                                   ↓
Learning events → learner profile → dynamic path → quiz → staged hints
```

The learning loop follows:

```text
Retrieval → Validation → Memory → Planning → Action
```

## Features

- Local PDF import and page-aware text extraction
- SQLite FTS5 search with Chinese segmentation support
- Optional local or BYOK AI providers
- Inline, page-linked answer citations
- Code-level citation range and coverage validation
- Persistent learning events and auditable mastery estimates
- Dynamic learning paths derived from document structure and learner state
- Assessable quizzes with two-stage hints
- Desktop (pywebview) and browser UI sharing the same frontend
- Optional MCP and localhost API integration

## Quick start: isolated competition demo

### Requirements

- Python 3.11–3.14
- macOS is the primary tested desktop platform
- A modern browser for Web mode

```bash
git clone https://github.com/dongyanxun45-cell/prism-library-open.git
cd prism-library-open
/opt/homebrew/bin/python3 -m venv .venv  # macOS; use any Python 3.11+ elsewhere
source .venv/bin/activate
pip install -r requirements.txt
python demo/setup_demo.py
SHUSOU_DATA="$PWD/.demo-data" python web_server.py 8766
```

Open `http://127.0.0.1:8766`. The server prints a newly generated local access password on first launch.

The demo uses `demo/Open_Epidemiology_Notes.pdf`, an original five-page learning resource released under CC BY 4.0. Demo state is written only to `.demo-data/`, which is ignored by Git.

### Run with an empty isolated library

```bash
mkdir -p .local-data
SHUSOU_DATA="$PWD/.local-data" python web_server.py 8766
```

Upload a text-layer PDF through the browser. Configure an AI provider in Settings only if you want generated answers; local search, PDF reading, and the seeded demo remain usable without committing credentials.

## Desktop mode

```bash
SHUSOU_DATA="$PWD/.local-data" python launcher.py
```

The source checkout is the supported review path. Signed/notarized commercial binaries, production deployment configuration, and brand source assets are not distributed in this repository.

## Tests

```bash
python -m unittest discover -s tests -p 'test_*.py'
```

Some integration tests require optional platform capabilities. Core retrieval, citation, security, learning-profile, path, quiz, UI-bridge, and cleanup tests run from the source tree.

## Data and security boundaries

Never commit:

- `.env` files, API keys, tokens, passwords, or provider credentials
- SQLite databases, answer caches, logs, or personal learning records
- copyrighted or privately licensed PDFs
- local model weights or machine-specific configuration

See [SECURITY.md](SECURITY.md) and [PRIVACY.md](PRIVACY.md).

## License and commercial use

The original source code in this repository is licensed under the **GNU Affero General Public License v3.0**. See [LICENSE](LICENSE).

Copyright © 2026 Yanxun Dong.

A separate commercial license may be available for organizations that need to incorporate Prism Library code into proprietary software or provide a modified network service without AGPL source-disclosure obligations. See [COMMERCIAL-LICENSING.md](COMMERCIAL-LICENSING.md).

The names **Prism Library** and **棱镜书库**, associated logos, and official visual identity are not licensed as trademarks under the AGPL. See [TRADEMARKS.md](TRADEMARKS.md).

Third-party components remain governed by their own licenses. See [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).

## Competition disclosure

This public snapshot is provided for transparent technical review. It does not contain the private development repository’s Git history, production data, credentials, copyrighted study materials, payment systems, or unreleased operational tooling. The omission of those materials does not replace any event-specific originality, eligibility, or submission requirement.

## Contributing

Bug reports and documentation corrections are welcome. External source-code contributions are not currently merged until a formal Contributor License Agreement process exists, preserving a clear dual-licensing chain. See [CONTRIBUTING.md](CONTRIBUTING.md).
