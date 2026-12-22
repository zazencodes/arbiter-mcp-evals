# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Added
- `arbiter diff OLD NEW` to compare repeated case pass rates between saved runs, including abstention failures, model-call errors, and added or removed coverage.
- `arbiter diff --fail-on-regression` for a nonzero exit status when a matched case regresses.
### Fixed
- Bound `langchain-mcp-adapters` below 0.2 and `mcp` below 2 to keep fresh installs compatible with LangChain 0.3.
- Add the documented `-y/--yes` option to `arbiter execute` to skip confirmation.
- Correct the Quickstart package name to `arbiter-mcp-evals` and document the `council` dashboard command.

## [0.1.0] - 2025-09-21

### Added
- Initial release of Arbiter CLI
  - Commands:
    - `execute`: Run an evaluation suite from a configuration file
    - `genesis`: Create an example configuration file
    - `forge`: Interactively generate a custom evaluation config
    - `council`: Launch a local dashboard to review an eval results JSON
  - LLM-as-judge with rule checks and summary metrics
  - Cost estimation via LiteLLM pricing metadata

