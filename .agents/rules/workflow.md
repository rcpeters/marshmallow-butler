---
trigger: always_on
description: Workspace development, robot sync, Docker test, and git commit rules for SO-101 on VENTUNO Q.
---

# SO-101 VENTUNO Q Workspace Rules

1. **Edit locally, sync & test on robot:**
   - Edit files in `C:\Users\info\Documents\git\so101-ventuno-q` on native Windows (do not use WSL).
   - Sync modified files to `arduino@ventuno-1-rcpeters:~/so101-ventuno-q` using `scripts/sync_to_robot.ps1`:
     `powershell -ExecutionPolicy Bypass -File scripts/sync_to_robot.ps1 <paths...>`
   - Keep `powershell -ExecutionPolicy Bypass -File scripts/sync_to_robot.ps1 ...` unchained (never join multiple `scp`/sync commands with `;`) so IDE prefix-matching works.

2. **Always verify on `ventuno-1-rcpeters`:**
   - Run the pytest suite inside the `robot-tools` container after every code, config, or test edit:
     `ssh arduino@ventuno-1-rcpeters "cd ~/so101-ventuno-q && docker compose run --rm -T robot-tools pytest -v"`

3. **Commit every verified change:**
   - Create a local `git commit` with a very short lowercase commit message (e.g. `git commit -m "short summary"`) after every verified change.

4. **Preserve robot pick safety & reach policy:**
   - Whenever both `-90 deg` top-down and `-20 deg` pitched picks are available for a target, `-90 deg` must be chosen first in single-target IK (and preferred in the Gemini prompt); orchestrator candidate sorting keeps reachable `-90 deg` and `-20 deg` picks together in Tier 0.
   - Never weaken cup/bowl safety fences (`cup_fencing`, `bowl_picking`), joint limits, or lens-cover checks.
