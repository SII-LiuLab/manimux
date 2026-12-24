---
name: manimux
description: Prepare a first demo or experiment, including environment setup and the default manual launch commands.
---

# ManiMux

Never start hardware services, connect a robot or cause motion without explicit permission.

For a demo or experiment, follow the [shared launch rule](../../AGENTS.md#who-starts-the-services).
Do not start any service unless explicitly asked. Default to the four-command
[manual handoff](../manimux-deploy/SKILL.md#manual-launch-commands).

- **Real robot:** reuse verified settings. On a fresh clone, resolve the
  [station and environments](../manimux-station-setup/SKILL.md), then the
  [checkpoint and inference contract](../manimux-inference/SKILL.md). Add a
  [trial plan](../manimux-experiments/SKILL.md) only for a scored study.
- **No hardware:** use the [offline preview](../manimux-deploy/SKILL.md#offline-preview).
  Never silently substitute it for the requested robot.
- **Questions, analysis or edits only:** use the [task table](../../AGENTS.md).
  A repeat-count edit alone needs no deployment work.
