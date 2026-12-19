# AGENTS.md

Basalt is a local inference engine built for NVIDIA Blackwell (sm_120, and sm_121 on the integrated Blackwell of an Arm64
machine) on Linux and Windows. A model runs on one Blackwell GPU, optionally with more GPUs as peer expert tiers, and, for the mixture-of-experts models, system RAM holding the rest (a dense model runs fully on one GPU). The C++/CUDA engine is in `src/` and `include/`, each model's own code under `src/models/<model>`, and the Python server with an OpenAI- and Anthropic-compatible API is in `serve/`.

## Rules

[CONTRIBUTING.md](CONTRIBUTING.md) is the project's rulebook and applies to agents in full: scope, platform and model layering, one fast path, what every change must include, benchmark hygiene, commits and docs. The rules below are only for agents.

- **Design the end state first.** Before writing code, design the architecture properly and read similar code. If a model already implements the feature, reuse that logic or make it shared. Do not propose features or improvements before testing them and checking the architecture.
- **Flag odd numbers.** Sanity-check every result before reporting it (size against speed, run-to-run spread, earlier numbers) and report anything odd with its suspected cause.
- **Read before answering.** Check the code, docs and existing results before stating a fact about Basalt.
- **Prevent duplicate PRs and require evidence.** Before proposing or opening a PR, check open issues and PRs for the same work. Don’t claim ABBA or KLD validation is complete unless the underlying run evidence is available, verifiable, and tied to the candidate and baseline revisions.
- **No amends, no force-pushes.** Always make new commits.
- **PR merges.** Use rebase and merge so commit messages keep their titles (prefer rebase and merge for larger commits; squash is fine for smaller commits).
- **Don't push or publish anywhere** (GitHub, HF, any remote) without the user's approval.
- **Don't write tools nobody asked for.**

## Granite-Ampere fork workflow

- Repository: `https://github.com/k4noe/Granite-Ampere` (`origin`, the push target). `upstream` is fetch-only from `dunkman/Basalt-Ampere`; never push to `upstream`.
- **Always update `CHANGELOG.md` before every push to GitHub.** Add the entries for the commits being pushed under `## [Unreleased]` (`Added`, `Changed`, `Fixed`, `Removed`) or cut a dated version heading; the changelog commit must be part of the same push. Do not push user-visible changes without a matching changelog entry.
- Web console branding is **Granite-Ampere**; keep requirements, supported models and supported weight formats (NVFP4, MXFP8, MXFP4, FP8, int8, GGUF, KV formats) current in `README.md`.
