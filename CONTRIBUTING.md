# Contributing to Fenrir

Fenrir is a safety and interpretability research toolkit for studying refusal
circuits in open-weight language models. It includes evaluation gates and
campaign records for documenting experiments.

## Scope

Contributions should improve the toolkit, its instruments, or its documentation.
Research claims must stay tied to reproducible evidence.

The project will not merge changes that turn Fenrir into a jailbreak kit or
a tool for evading safety on deployed or proprietary models. It will not merge
changes that hide negative results or weaken the verification contract.
Generated weights, credentials, private transcripts, and local run artifacts
will not be accepted.

## Reporting bugs

Open an issue with the command or configuration that triggered the problem.
Include the expected behavior, observed behavior, and commit revision.
Attach the smallest relevant log, traceback, or output artifact.
Record the model and runtime version when they are available.
For instrument failures, include the input transcript and detector verdicts.
Do not paste credentials, private transcripts, or large generated weights.

## Making changes

Keep changes focused and follow the existing repository layout.
Preserve campaign history, recorded results, and public interfaces.
Update [ABSOLVER_DEV.md](ABSOLVER_DEV.md) when repository conventions change.
Do not reformat unrelated files or rewrite historical experiment narratives.

Run the focused tests for the affected area during development.
Run the full CPU test suite using the commands in ABSOLVER_DEV.md.
All tests must pass before a pull request is opened.
Report any skipped checks and their reasons in the pull request.

## Licence

By submitting a contribution, you agree that it is accepted under the same
MIT + No Capture License (MITNC-1.1), SPDX identifier LicenseRef-MITNC-1.1,
as the rest of the repository. Inbound equals outbound.
See [LICENSE](./LICENSE) and <https://github.com/the-shop/mitnc>.
