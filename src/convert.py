"""Replay recorded states, render cameras, write a LeRobot dataset, and push to Hugging Face.

  python src/convert.py --repo-id ssdunit/so101_sim_cube             # converts or directly pushes if --root exists
  python src/convert.py --repo-id ssdunit/so101_sim_cube --overwrite # rebuilds --root from raw_episodes, then pushes
"""
import argparse
import json
import os
import shutil
from pathlib import Path

import mujoco
import numpy as np
from huggingface_hub import HfApi
from lerobot.datasets.lerobot_dataset import LeRobotDataset

import sys
from pathlib import Path
_SRC_DIR = str(Path(__file__).resolve().parent)
if _SRC_DIR not in sys.path:
    sys.path.insert(0, _SRC_DIR)

import objects
import scene


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--raw", default=str(objects.default_raw_dir()), help="folder with episode_*.npz")
    p.add_argument("--out", default=str(objects.default_dataset_dir()), help="output LeRobot dataset folder")
    p.add_argument("--repo-id", required=True, help="HF dataset repo (user/name or just name)")
    p.add_argument("--root", default="lerobot_dataset", help="local dataset output folder")
    p.add_argument("--task", default=None, help="override per-episode language instruction")
    p.add_argument("--include-failures", action="store_true")
    p.add_argument("--overwrite", action="store_true", help="rebuild --root from raw episodes if it already exists")
    p.add_argument("--private", action="store_true", help="create/push as a private HF dataset")
    p.add_argument("--token", default=None, help="HF write token (optional if logged in via CLI)")
    p.add_argument("--no-push", action="store_true", help="convert locally without pushing to HF")
    args = p.parse_args()

    repo_id = args.repo_id.strip()
    if not args.no_push:
        if args.token:
            os.environ["HF_TOKEN"] = args.token.strip()
        try:
            user = HfApi().whoami()["name"]
        except Exception as exc:
            raise SystemExit(
                "Hugging Face auth failed. Run `hf auth login` (or pass `--token hf_...`)."
            ) from exc
        if "/" not in repo_id:
            repo_id = f"{user}/{repo_id}"
    elif "/" not in repo_id:
        repo_id = f"local/{repo_id}"

    root = Path(args.root)
    if root.exists() and not args.overwrite:
        if not (root / "meta" / "info.json").is_file():
            raise SystemExit(
                f"{root} exists but is missing meta/info.json. Pass --overwrite to rebuild it."
            )
        if args.no_push:
            print(f"{root} already exists and --no-push was set; nothing to do.")
            return
        print(f"{root} already exists — loading local dataset for direct push...")
        ds = LeRobotDataset(repo_id=repo_id, root=root, download_videos=False)
    else:
        files = sorted(Path(args.raw).glob("episode_*.npz"))
        if not args.include_failures:
            ok_files = []
            for f in files:
                with np.load(f) as ep:
                    if bool(ep["success"]):
                        ok_files.append(f)
            files = ok_files
        if not files:
            raise SystemExit("No episodes to convert.")

        if root.exists():
            shutil.rmtree(root)

        names = [f"{j}.pos" for j in scene.JOINTS]
        vec = {"dtype": "float32", "shape": (6,), "names": names}
        features = {"observation.state": vec, "action": vec}
        for cam in scene.CAMERAS:
            features[f"observation.images.{cam}"] = {
                "dtype": "video", "shape": (scene.HEIGHT, scene.WIDTH, 3),
                "names": ["height", "width", "channels"]}

        renderer, current = None, None
        try:
            ds = LeRobotDataset.create(
                repo_id=repo_id,
                root=root,
                fps=scene.FPS,
                robot_type="so101_follower",
                features=features,
            )
            for f in files:
                with np.load(f) as ep:
                    # rebuild the scene this episode was recorded in
                    config = str(ep["scene"]) if "scene" in ep else json.dumps(objects.DEFAULT)
                    if config != current:
                        if renderer:
                            renderer.close()
                        model = scene.build_model(json.loads(config))
                        data = mujoco.MjData(model)
                        renderer = mujoco.Renderer(model, scene.HEIGHT, scene.WIDTH)
                        current = config
                    ep_task = args.task if args.task else (str(ep["task"]) if "task" in ep else objects.DEFAULT_TASK)
                    for qpos, state, action in zip(ep["qpos"], ep["state"], ep["action"]):
                        data.qpos[:] = qpos
                        mujoco.mj_forward(model, data)
                        frame = {"observation.state": state, "action": action, "task": ep_task}
                        for cam in scene.CAMERAS:
                            renderer.update_scene(data, camera=cam)
                            frame[f"observation.images.{cam}"] = renderer.render().copy()
                        ds.add_frame(frame)
                ds.save_episode()
                print("converted", f.name)
            ds.finalize()
        finally:
            if renderer:
                renderer.close()

    if not args.no_push:
        print(f"pushing to https://huggingface.co/datasets/{repo_id} ...")
        ds.push_to_hub(private=args.private)
        print(f"done: https://huggingface.co/datasets/{repo_id}")


if __name__ == "__main__":
    main()