---
name: publish
description: Publish a trainworld update, or do one of the jobs that go with it (shonei-server deploy, open-source sync, PR reply, R2 purge). Run it when an update is about ready, before asking Anita for the publish yes
argument-hint: "[version]"
---

For the trainworld orchestrator. The steps are in `trainworld/docs/orchestrator/publish.md`: read it whole now, then
follow the section for the job, from "Before asking for the yes" for an update. A step that needs changing is changed
there. This file holds only what needs Anita's word:

- **Every step that publishes, deploys or pushes the website** happens only on Anita's word for that exact action, never
  overnight. The permission check refuses deploys and ssh unless her latest message says yes to that action.
- **Her OK on new player text.** A publish waits for her OK on every new player-visible line that she hasn't
  already acknowledged, in-game strings and changelog lines alike. Her yes to the release is not an OK on the wording,
  and neither is the board's changelog review. Put the exact strings in the message as the one blocking question, and
  hold the publish until she answers.
- **A reply on an open-source PR**: she sees each one before it is posted.
