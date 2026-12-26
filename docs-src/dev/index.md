# Development

- **This repo's development MECHANISM is the family's, and it lives in `dev-lab`.** Until 2026-09-16 there was none written here at all — no `docs-src/` tree and no page describing how a verdict is produced, how a lane lands, or what the box rations. This directory is that tree's first content.
- **These pages are POINTED AT, never copied.** A shared document each repo copies is the fork the sharing removes. The table below is what `dev_lab.dev.devdocs.pointer_table` renders, so a page renamed there does not leave this one quietly wrong.
- **The rule split:** `AGENTS.md` is the one always-loaded page and holds HARD CONSTRAINTS ONLY (`.claude/rules/` retired 2026-11-24); the universal rule STATEMENTS are `dev_lab.dev.rules` rows cited by ID; the MECHANISM is below.
- Reach the shared tree at `../../../dev-lab/docs-src/dev/` when dev-lab is checked out beside this repo, or read the same files on the forge. **The tree is rendered only as a downstream repo's `family` sub-site; this repo has no hand-written-markdown renderer** — `scripts/pdoc.py` builds the API reference and nothing else, so here these pages are read as markdown. Saying so is the point: a reader expecting a portal and finding markdown has been told something false.

## The family's pages

| page | what it covers |
|---|---|
| [Onboarding a repo](https://github.com/DawnEver/dev-lab/blob/c9a4739df2ff9695bb6bbff6a099dd7a619932c9/docs-src/dev/onboarding.md) | The one call, every declaration a new repo supplies, and the order that matters |
| [The family architecture](https://github.com/DawnEver/dev-lab/blob/c9a4739df2ff9695bb6bbff6a099dd7a619932c9/docs-src/dev/architecture.md) | The normative spec: repo kinds, branch flow, HPC, consent, six contracts and their gaps, the constitution |
| [Development architecture and topology](https://github.com/DawnEver/dev-lab/blob/c9a4739df2ff9695bb6bbff6a099dd7a619932c9/docs-src/dev/topology.md) | The map: repo family, branch flow, forges and identities, hosts, consent, config files, setup and rotation |
| [The three participants](https://github.com/DawnEver/dev-lab/blob/c9a4739df2ff9695bb6bbff6a099dd7a619932c9/docs-src/dev/the-three-participants.md) | Who does what: the human, the authors, the producers, the forge and the integrator |
| [The verdict model](https://github.com/DawnEver/dev-lab/blob/c9a4739df2ff9695bb6bbff6a099dd7a619932c9/docs-src/dev/verdict-model.md) | What a verdict is, the tiers, and which destination needs which forge parts |
| [Testing discipline](https://github.com/DawnEver/dev-lab/blob/c9a4739df2ff9695bb6bbff6a099dd7a619932c9/docs-src/dev/testing-discipline.md) | The lightweight/heavy partition, xfail never skip, one test session per box |
| [Branch layers](https://github.com/DawnEver/dev-lab/blob/c9a4739df2ff9695bb6bbff6a099dd7a619932c9/docs-src/dev/branch-layers.md) | Trunk, integration and child branches: what each proves and the one verb that moves it |
| [Alignment](https://github.com/DawnEver/dev-lab/blob/c9a4739df2ff9695bb6bbff6a099dd7a619932c9/docs-src/dev/alignment.md) | How every branch keeps shared bookkeeping out of merge conflicts |
| [Fan-out](https://github.com/DawnEver/dev-lab/blob/c9a4739df2ff9695bb6bbff6a099dd7a619932c9/docs-src/dev/fanout.md) | Parallel work in worktrees: environments, subagent bases, measuring, landing |
| [The shared checkout](https://github.com/DawnEver/dev-lab/blob/c9a4739df2ff9695bb6bbff6a099dd7a619932c9/docs-src/dev/shared-checkout.md) | What breaks when several parties write one checkout, and the habits that prevent it |
| [Killed runs and orphans](https://github.com/DawnEver/dev-lab/blob/c9a4739df2ff9695bb6bbff6a099dd7a619932c9/docs-src/dev/orphans.md) | What survives a stopped run, why a lock judges liveness, and how to reap |
| [Box resources](https://github.com/DawnEver/dev-lab/blob/c9a4739df2ff9695bb6bbff6a099dd7a619932c9/docs-src/dev/box-resources.md) | What one workstation rations, and the broker every run declares its cost to |
| [The forge](https://github.com/DawnEver/dev-lab/blob/c9a4739df2ff9695bb6bbff6a099dd7a619932c9/docs-src/dev/forge.md) | Parts, claims, `forge serve`, scheduling and `forge queue`: how a sha gets its verdict |
| [How a task hears the forge](https://github.com/DawnEver/dev-lab/blob/c9a4739df2ff9695bb6bbff6a099dd7a619932c9/docs-src/dev/forgefeed.md) | One issues-since read per repository, task:<slug> labels, inboxes |
| [Storage kinds](https://github.com/DawnEver/dev-lab/blob/c9a4739df2ff9695bb6bbff6a099dd7a619932c9/docs-src/dev/storage.md) | Where output, venvs, worktrees and caches live; one resolver, machine-bound |
| [IR schemas](https://github.com/DawnEver/dev-lab/blob/c9a4739df2ff9695bb6bbff6a099dd7a619932c9/docs-src/dev/ir-schema.md) | One TOML declaration of an IR, its quantities catalogue, and the Python and Rust generated from it |
| [Adding a forge workstation](https://github.com/DawnEver/dev-lab/blob/c9a4739df2ff9695bb6bbff6a099dd7a619932c9/docs-src/dev/adding-a-workstation.md) | The light role's template, the deploy step by step, verifying and retiring a host |
| [The integration branch](https://github.com/DawnEver/dev-lab/blob/c9a4739df2ff9695bb6bbff6a099dd7a619932c9/docs-src/dev/integration.md) | The path of one change, the roles, the integration tick, `forge sync`, `integrate promote`, the merge audit |
| [Issues](https://github.com/DawnEver/dev-lab/blob/c9a4739df2ff9695bb6bbff6a099dd7a619932c9/docs-src/dev/issues.md) | An issue is intent; its state is derived from refs and parts; claims and priority are labels and comments |
| [HPC clusters](https://github.com/DawnEver/dev-lab/blob/c9a4739df2ff9695bb6bbff6a099dd7a619932c9/docs-src/dev/hpc.md) | A cluster is one more `forge serve` host: grants, the one-line deploy, runs, records |
| [Submitting research from a workstation](https://github.com/DawnEver/dev-lab/blob/c9a4739df2ff9695bb6bbff6a099dd7a619932c9/docs-src/dev/hpc-from-a-workstation.md) | A session's own cluster jobs: reach, grants, build, submit, gather, and which account takes them |
| [Short-lived ssh certificates](https://github.com/DawnEver/dev-lab/blob/c9a4739df2ff9695bb6bbff6a099dd7a619932c9/docs-src/dev/ssh-certificates.md) | The consent code's output as an ssh user certificate: CA row, lifetime and skew, KRL, N/N-1 rollout |
| [Artifacts](https://github.com/DawnEver/dev-lab/blob/c9a4739df2ff9695bb6bbff6a099dd7a619932c9/docs-src/dev/artifacts.md) | A run's declared outputs: the store, its layout and its retention |
| [Retirement](https://github.com/DawnEver/dev-lab/blob/c9a4739df2ff9695bb6bbff6a099dd7a619932c9/docs-src/dev/retirement.md) | The archive keeps old code, the registry keeps a dead spelling dead |
| [The docs pipeline](https://github.com/DawnEver/dev-lab/blob/c9a4739df2ff9695bb6bbff6a099dd7a619932c9/docs-src/dev/docs-pipeline.md) | The three properties a docs builder holds, and why a skipped sub-site is announced |
| [Translations](https://github.com/DawnEver/dev-lab/blob/c9a4739df2ff9695bb6bbff6a099dd7a619932c9/docs-src/dev/translations.md) | A declared language`s `<stem>.<tag>.md` beside its `<stem>.md` carries its own script, and the non-ASCII goal |
| [Third-party notices](https://github.com/DawnEver/dev-lab/blob/c9a4739df2ff9695bb6bbff6a099dd7a619932c9/docs-src/dev/notices.md) | The license notice built from the installed environment (Python, Cargo, npm); an unknown license refuses |
| [Worktrees stay inside](https://github.com/DawnEver/dev-lab/blob/c9a4739df2ff9695bb6bbff6a099dd7a619932c9/docs-src/dev/worktrees.md) | Every checkout lives under `<repo>/.claude/worktrees/<name>` |
| [One branch per session](https://github.com/DawnEver/dev-lab/blob/c9a4739df2ff9695bb6bbff6a099dd7a619932c9/docs-src/dev/branch-set.md) | The declared branch set, merge-or-delete, and the push-time check |
| [Auto mode runs the doors](https://github.com/DawnEver/dev-lab/blob/c9a4739df2ff9695bb6bbff6a099dd7a619932c9/docs-src/dev/auto-doors.md) | Local cleanup and run stops are checked doors both clients allow unprompted |
| [Refusals](https://github.com/DawnEver/dev-lab/blob/c9a4739df2ff9695bb6bbff6a099dd7a619932c9/docs-src/dev/refusals.md) | Every deny refusal is a clause, a door and a pointer; the full text of each row |
| [The devlab host: mail between sessions](https://github.com/DawnEver/dev-lab/blob/c9a4739df2ff9695bb6bbff6a099dd7a619932c9/docs-src/dev/devlab-host.md) | One `mail` verb any session sends with, one `MailTransport` behind it; PROPOSED, waiting on the receipt |
| [Every wall teaches](https://github.com/DawnEver/dev-lab/blob/c9a4739df2ff9695bb6bbff6a099dd7a619932c9/docs-src/dev/feedback.md) | The feedback layers, the wall ledger, and closing a gap before the task |
| [Project files](https://github.com/DawnEver/dev-lab/blob/c9a4739df2ff9695bb6bbff6a099dd7a619932c9/docs-src/dev/project-files.md) | Every project file is rendered from a family base plus a delta, or owned by the repo; hooks and CI are TOML |

## What this repo has, and what it does not

- **A mechanism a page describes is not automatically present here**, and assuming it is would be an instruction this repo cannot follow.
- PRESENT: the Makefile's lint and test targets, `scripts/pdoc.py`, and the lane and worktree hazards, which are properties of the box and of git rather than of any repo.
- NOT PRESENT: a tiered gate runner with a case library and live solver engines. That one is a downstream repo's, and the portable substitute the family ships is `python -m dev_lab.dev.verify`, which produces the same verdict shape without needing any of it.
- This repo's own subject — the optimizers, their operators and their problem definitions — has no page yet; when one is written it belongs here rather than in the shared tree, because its subject changes the moment you change repos.
