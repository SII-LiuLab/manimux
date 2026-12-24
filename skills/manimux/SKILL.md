---
name: manimux
description: Help someone get started with ManiMux, prepare their first real robot demo or plan a scored experiment.
---

# ManiMux

Never start hardware services, connect a robot or cause motion without explicit permission.

For general onboarding, carry out the [README Demo Run prompt](../../README.md#start-with-prompts)
in the current checkout. For a study or method comparison, use the Experiment
prompt and confirm the plan before writing it. Follow the
[first conversation](../../AGENTS.md#first-conversation) and
[shared launch rule](../../AGENTS.md#who-starts-the-services).
Do not start any service unless explicitly asked. Default to the four-command
[manual handoff](../manimux-deploy/SKILL.md#manual-launch-commands).

- **Real robot:** reuse verified settings. On a fresh clone, resolve the
  [station and environments](../manimux-station-setup/SKILL.md), then the
  [checkpoint and inference contract](../manimux-inference/SKILL.md). Add a
  [trial plan](../manimux-experiments/SKILL.md) only for a scored study.
- **Hardware-free preview requested:** use the [offline preview](../manimux-deploy/SKILL.md#offline-preview).
  A disconnected preparation machine alone does not imply this choice.
- **Questions, analysis or edits only:** use the [task table](../../AGENTS.md).
  A repeat-count edit alone needs no deployment work.
