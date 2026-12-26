# SO-101 MuJoCo Sim Teleop & Dataset Recorder

A lightweight MuJoCo simulation environment for the **SO-101** robot arm with a **tablet/phone-friendly web teleop interface**, an **interactive 3D scene editor**, **ACT rollout XML export**, and direct **LeRobot dataset conversion + Hugging Face Hub upload**.

![SO-101 Teleop Demo](docs/media/teleop-demo.gif)

---

## Features

- **Web & Tablet Teleop (`src/web_teleop.py`):** Control the SO-101 arm over local Wi-Fi from a phone, tablet or desktop browser with binary WebSocket streaming (up to 30 FPS).

- **Desktop Teleop (`src/teleop.py`):** Record episodes directly on PC using mouse IK backdriving, keyboard shortcuts, or a real SO-101 leader arm via Feetech serial.

- **Interactive 3D Scene Editor (`src/editor.py`):** Click "**+ Scene**" in the navbar (or run standalone) to add, drag, rotate, scale, and configure tabletop training objects, or upload your own `.stl` meshes.

- **Optional Object Library Submodule (`assets/objects/`):** Ships with 12 graspable tabletop objects (blocks, bottle, toy car, board duster, drop boxes, cup, sponge, domino, peg). Works out of the box even without the submodule using custom objects.

- **Per-Episode Language Instructions:** Edit the task prompt live in the UI (default: *"Pick up the red cube and place it in the green box"*). Each episode saves its own scene layout and instruction for multi-task LeRobot datasets.

- **One-Click ACT Rollout XML Export:** Download a self-contained `so101_scene.zip` (`scene.xml`, STL meshes, `scene_config.json`, and `rollout_helper.py`) for policy evaluation videos.

## Interface Previews

### Web Teleop (Tablet / Desktop)

![Web Teleop UI](docs/media/web-teleop.png)

### 3D Scene Editor

![Scene Editor UI](docs/media/scene-editor.gif) 

---

## Project Structure

```text
so101-sim/
├── assets/
│   └── objects/                # Optional Git submodule (so101-objects catalog)
├── docs/
│   └── media/                  # README screenshots & teleop demo GIF
├── src/
│   ├── __init__.py
│   ├── scene.py                # MjSpec builder, cameras, mesh-fitted gripper pads
│   ├── objects.py              # Catalog loader, config/task I/O, XML zip exporter
│   ├── drag.py                 # Desktop mouse IK backdriving
│   ├── editor.py               # Scene editor FastAPI router & standalone server
│   ├── teleop.py               # Desktop Tkinter teleop + episode recorder
│   ├── web_teleop.py           # Web teleop server + local follower window
│   └── convert.py              # Replay .npz episodes -> LeRobot dataset -> HF Hub
├── web/
│   ├── teleop/                 # Web teleop frontend (HTML / CSS / JS)
│   │   ├── index.html
│   │   ├── styles.css
│   │   └── app.js
│   └── editor/                 # Scene editor frontend (HTML / CSS / JS)
│       ├── index.html
│       ├── styles.css
│       └── app.js
├── .gitignore
├── requirements.txt
└── README.md
```

---
## Quick Install (`pip`)

Install directly from GitHub without cloning (`SO-ARM100` meshes auto-download on first run):

```bash
pip install git+https://github.com/ssdunit/so101-sim.git
so101-web
```

Update to the latest version anytime:

```bash
pip install --upgrade --force-reinstall --no-deps "so101-sim @ git+https://github.com/ssdunit/so101-sim.git"
```

## Installation

**Requirements:** Python 3.12+ and Git.

1. **Clone this repository** (with the optional object library submodule):
   ```bash
   git clone --recurse-submodules https://github.com/ssdunit/so101-sim.git
   cd so101-sim
   ```
   *(If you cloned without `--recurse-submodules`, the editor still works in custom-object mode. Pull the object library anytime with `git submodule update --init`.)*

2. **Clone the SO-101 robot meshes** next to the repo root:
   ```bash
   git clone --depth 1 https://github.com/TheRobotStudio/SO-ARM100.git
   ```

3. **Create a virtual environment and install dependencies:**
   ```bash
   python -m venv .venv
   # Windows:
   .venv\Scripts\activate
   # Linux / macOS:
   source .venv/bin/activate

   pip install -r requirements.txt
   ```
   *(Only if using a physical SO-101 leader arm: `pip install "lerobot[feetech]==0.7.1"`)*

---

## CLI Usage Guide

All tools install as standalone commands. By default, downloaded meshes, recorded episodes (`raw_episodes/`), and converted datasets (`lerobot_dataset/`) are stored inside `~/.cache/so101-sim`.

### 1. Set a Custom Cache Directory (Optional)

If you want episodes, datasets, and downloaded meshes stored on another drive or folder:
```bash
# Save permanently across runs
so101-web --set-cache-dir /path/to/so101_cache

# Override for a single run only
so101-web --cache-dir /path/to/temp_cache
```

### 2. Record Episodes

```bash
# Web / tablet teleop (recommended)
so101-web

# Headless mode (no local MuJoCo window on the host PC)
so101-web --no-window

# Save episodes to a custom folder instead of the cache
so101-web --out ./my_episodes

# Desktop Tkinter teleop (keyboard/mouse IK or real Feetech leader arm)
so101-teleop
```

*On launch, the terminal prints the active Episodes: folder where .npz recordings are saved.*

### 3. Convert to LeRobot Dataset & Upload
Log in to Hugging Face once:

```bash
hf auth login
```

Then convert your saved episodes and push to the Hub:

```bash
so101-convert --repo-id <your-username>/<dataset-name>
```

Useful flags:

`--raw <path>` read `.npz` episodes from a custom folder

`--out <path>` write the LeRobot dataset to a custom folder

`--no-push` convert locally without uploading to Hugging Face

`--overwrite` rebuild the dataset from scratch

`--private` create a private Hugging Face dataset repo

`--include-failures` keep episodes where the object did not land inside a box

By default, **Record** then **Save** (`R`) keeps the episode tagged OK, `F` keeps it tagged as a miss (with `--label` there is also a **Save Miss** button), and **Discard** (`X`) throws it away. OK/miss labelling is optional: start `so101-web --label` or `so101-teleop --label`, and after **Stop** choose **Save OK** (`R`), **Save Miss** (`F`) or **Discard** (`X`). `so101-convert` skips misses unless you pass `--include-failures`. The "In box" tag is only an on-screen hint.

`--task "..."` override saved per-episode language instructions

### 4. Scene Editor & ACT Rollout Export

```bash
# Open the standalone 3D scene editor
so101-editor

# Export a self-contained so101_scene.zip for ACT policy evaluation videos
so101-export
```

## Recording Episodes

### Option A: Web / Tablet Teleop (Recommended)
```bash
python src/web_teleop.py
# Headless (no local PC window, faster on laptops/servers):
python src/web_teleop.py --no-window
```
Open the printed **Local** URL on your PC or the **Tablet** URL (`http://<your-lan-ip>:8000`) on a phone/tablet connected to the same Wi-Fi.

- **1-finger drag on a link:** IK-lead the arm
- **Drag empty space:** Orbit camera
- **2-finger pinch / drag:** Zoom and pan
- **Close / Open Gripper:** Hold paddles
- **+ Scene:** Open the 3D scene editor, place objects, and click **Done**
- **Record / Save:** Captures raw trajectories into `raw_episodes/episode_XXXX.npz` along with the scene layout and language instruction

### Option B: Desktop Teleop
```bash
# Keyboard & mouse IK:
python src/teleop.py

# Physical SO-101 leader arm (calibrate first with `lerobot-calibrate`):
python src/teleop.py --port /dev/ttyACM0 --id my_leader
```
**Desktop Controls:** `A/D` pan · `W/S` lift · `I/K` elbow · `J/L` wrist flex · `U/O` wrist roll · `N/M` gripper · `R` record/save OK · `F` save miss · `X` discard · `Space` reset scene · `H` ready pose · `G` toggle collision pads.

### Standalone Scene Editor & XML Export
```bash
python src/editor.py              # Standalone editor on http://127.0.0.1:8001/editor
python src/objects.py             # Export so101_scene.zip for ACT rollouts
```

---

## Converting to LeRobot Dataset & Pushing to Hugging Face

1. **Authenticate with Hugging Face** (one-time):
   ```bash
   hf auth login
   ```

2. **Convert recorded episodes and push to the Hub:**
   ```bash
   python src/convert.py --repo-id <your-hf-username>/<Task-name>
   ```
   Common flags:
   - `--overwrite` - rebuild `lerobot_dataset/` from `raw_episodes/`

   - `--no-push` - convert locally without uploading
   - `--include-failures` - include episodes where the object did not end inside a box
   - `--task "..."` - override per-episode saved language instructions
   - `--private` - push as a private Hugging Face dataset

   *(On headless Linux servers, prefix with `MUJOCO_GL=egl`.)*
