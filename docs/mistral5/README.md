# Mistral5 step briefs

One file per step of [the plan](../mistral5-plan.md): `step-00.md`, `step-01.md`, ...
A brief is written only after its open choices have been agreed with the maintainer.

Each file has two parts:

1. **Brief** (written by Claude): goal, files it may touch, what it reuses (PR #48 lines, lab
   patch, SYNC kernel), decisions already taken, gate (test, reference, pass criterion), out of
   scope, what to report.
2. **Report** (appended by Codex): what was done, the gate result with numbers, the commit on
   branch `mistral5`, and anything that needs a decision.

Work happens in a separate worktree on branch `mistral5` off `main`. Tests stay short (1–2 min).
A failing gate is fixed before the next step.
