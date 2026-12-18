# Pull requests

How to send a change to quartz. The rules apply to everyone, and to coding agents in
particular: most PRs here are written with one, and an agent will produce a large,
mixed diff unless it is told not to.

## Small and focused, or work gets dropped

A PR should do **one thing**: one fix, one optimisation, one feature. When a PR mixes
several, the maintainer has to split it before it can be tested, and the parts that
cannot be tested, show no gain on their own, or conflict with main are dropped. Work
that would have gone in as its own PR is lost in the split.

So:

- **One concern per PR.** Decode, prefill, sampling, the loader, the server and the UI
  are separate PRs. A bug found along the way is its own PR.
- **Refactors on their own.** Moving or renaming code goes in a PR that changes no
  behaviour (bit-identical output), never mixed with a feature or a speed-up.
- **No unrelated churn.** No reformatting, reordering or comment rewrites outside the
  lines the change needs.
- **Stack dependent work.** If B needs A, open A, then B on top of it, and say so in both
  descriptions. Each must make sense and pass on its own.
- **Measured, not bundled.** Each optimisation comes with its own before/after numbers.
  A change that is neutral on its own does not ride along with one that is a gain.
- **Small enough to review in one sitting.** If the description needs a list of
  unrelated bullet points, it is more than one PR.

### The exception: a new model

A new architecture may be a large PR, because it cannot be split into working pieces.
It must still keep to its own code:

- The model lives in `quartz/arch/<arch>/`, plus the registration points listed in
  [Adding a model](adding-a-model.md#layout) (the create table, the tokenizer row, the
  chat dialect, a vision encoder if it has one).
- Changes to shared code (`quartz/core`, `quartz/kernels`, the loader, the scheduler,
  the server) that the model needs go **first, in their own small PR**, with proof that
  every existing model stays bit-identical.
- Validation as in [Adding a model](adding-a-model.md#validation).

## Before opening the PR

1. **Rebase onto current `main`.** A PR based on an old main is rebased by the
   maintainer, which is where work gets lost.
2. **Build every variant the change can reach**, not only your own setup:

   ```bash
   make -j16              # two cards
   make tp4 tp4_tp        # four cards: 2x2 and 4-way
   make kvq8 tp4-kvq8     # Q8_0 KV cache
   ```

3. **Test it** as [Testing](testing.md) describes, with short, decisive runs:
   - **Greedy A/B:** the same prompts on the old and the new build give the same token
     ids. A difference is a bug unless it starts at a near-tie and you show that it does.
   - **The model's own checks:** for Qwen4 decode and verify, `QZ_Q4_MSCHK=2`, with all
     bits ok; for Inkling, `QZ_INK_MSCHK`.
   - **Concurrent requests:** if you touched the scheduler, batching or the KV store, a
     batch run against a solo run.
   - **The server's gates:** if you touched the server or the UI, `tests/python` and
     `tests/node`.
   - **Speed:** for a speed claim, before and after on the same machine, same power limit,
     several runs, with the spread.
4. **Keep the other card counts unchanged.** Code for four cards sits behind `Q4_TP`,
   `Q4_PP` or `QZ_NC`, so the two-card build compiles to the same code. If you have only
   one setup, say so. "Compile-checked only" is an honest and acceptable answer; an
   untested path presented as tested is not.
5. **Check the diff.** It contains only your change: no logs, traces, model files, local
   paths, keys or scratch scripts.

## The description

- **What and why**, in a few sentences. Link the issue it fixes.
- **How it was tested:** the hardware, the commands and environment variables, and the
  results (tokens identical, checks passing, the numbers). Paste real output, never
  expected output.
- **What was not tested** (card counts, models, modes), and anything risky.
- **For a stacked PR:** what it builds on.

## Commits

- The message says what changed and why, and how it was checked.
- The author is the person sending the PR. Do not add co-author or "generated with"
  lines: the repository's commit hook rejects them.
- A few clean commits are fine. Fix-up commits ("fix typo", "address review") are
  squashed before merge.

## For coding agents

Everything above, plus:

- **Read the docs first:** [Architecture](architecture.md), [Testing](testing.md), and
  [Adding a model](adding-a-model.md) when relevant. Follow the code's existing style.
- **Do only the task.** No speculative refactors, no "while I was here" changes, no new
  abstractions the change does not need.
- **Never claim a test you did not run.** Report what ran, on what, and with what result.
  If a check failed or was skipped, say so.
- **Stop and ask before large redesigns:** open an issue describing the plan first.
- **One task, one PR.** Several findings become several PRs, or an issue for the
  maintainer to decide.
- **Keep secrets and private paths out** of code, commits and descriptions.
