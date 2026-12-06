---
name: robot-sync-test
description: Use when syncing changes to the VENTUNO Q robot (ventuno-1-rcpeters), running Docker pytest suites or non-interactive CLI checks on the robot, pulling calibration/debug images back, or committing verified edits.
---

# Robot Sync, Remote Test & Commit Runbook

All hardware, camera, and Docker Python tests run on the robot host (`arduino@ventuno-1-rcpeters:~/so101-ventuno-q`), while edits happen on Windows (`C:\Users\info\Documents\git\so101-ventuno-q`).

## 1. Sync Modified Files to Robot

Sync explicit file paths in one compressed SSH transfer (unchained for allowlist matching):

```powershell
powershell -ExecutionPolicy Bypass -File scripts/sync_to_robot.ps1 src/main.py config/hardware.yaml
```

Or run with no arguments to sync all modified/untracked files from `git status --porcelain`:

```powershell
powershell -ExecutionPolicy Bypass -File scripts/sync_to_robot.ps1
```

## 2. Run Pytest in `robot-tools`

Full suite:

```powershell
ssh arduino@ventuno-1-rcpeters "cd ~/so101-ventuno-q && docker compose run --rm -T robot-tools pytest -v"
```

Targeted test filter:

```powershell
ssh arduino@ventuno-1-rcpeters "cd ~/so101-ventuno-q && docker compose run --rm -T robot-tools pytest -k <test_name> -vv"
```

## 3. Non-Interactive CLI Smoke Test on Robot

```powershell
ssh arduino@ventuno-1-rcpeters "cd ~/so101-ventuno-q && printf 'put one marshmallow in the cup\nquit\n' | docker compose run --rm -T robot-tools python3 -m src.main --mode cli"
```

## 4. Pull Debug Images or Updated Calibration Back

Pull runtime artifacts (`data/last_plan_debug.png`, `data/wrist_*_debug.jpg`, `data/*_measure_debug.jpg`) or recalibrated `config/arm_calibration.yaml` back to Windows:

```powershell
scp arduino@ventuno-1-rcpeters:~/so101-ventuno-q/data/last_plan_debug.png data/last_plan_debug.png
scp arduino@ventuno-1-rcpeters:~/so101-ventuno-q/config/arm_calibration.yaml config/arm_calibration.yaml
```

## 5. Commit Every Verified Change

After syncing and confirming `pytest -v` passes:

```powershell
git add <changed_files>
git commit -m "<very short lowercase summary>"
git status -s
```
