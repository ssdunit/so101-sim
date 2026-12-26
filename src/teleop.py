"""Leader window + follower window with episode recording.

  python src/teleop.py                        # keyboard/slider leader
  python src/teleop.py --port /dev/ttyACM0 --id my_leader   # real SO-101 leader
"""
import argparse
import json
import time
import tkinter as tk
from pathlib import Path

import mujoco
import numpy as np
from PIL import Image, ImageTk

import sys
from pathlib import Path
_SRC_DIR = str(Path(__file__).resolve().parent)
if _SRC_DIR not in sys.path:
    sys.path.insert(0, _SRC_DIR)

import objects
import scene
from drag import MouseDrag

# key -> (joint index, direction)
KEYS = {"a": (0, 1), "d": (0, -1), "w": (1, 1), "s": (1, -1), "i": (2, -1), "k": (2, 1),
        "j": (3, 1), "l": (3, -1), "u": (4, -1), "o": (4, 1), "n": (5, -1), "m": (5, 1)}
SPEED = [45, 45, 45, 60, 90, 120]  # units per second


class App:
    def __init__(self, args):
        self.out = Path(args.out)
        self.out.mkdir(parents=True, exist_ok=True)
        self.config = objects.load_config()
        self.task = args.task.strip() if args.task else objects.load_task()
        self.model = scene.build_model(self.config)
        self.data = mujoco.MjData(self.model)   # follower
        self.ldata = mujoco.MjData(self.model)  # leader (display only)
        self.renderer = mujoco.Renderer(self.model, 480, 640)
        self.rng = np.random.default_rng()
        self.held, self.released, self.frames = set(), {}, None
        self.review = False
        self.labeling = args.label
        self.tick_count = 0

        self.real = None
        if args.port:
            from lerobot.teleoperators.so_leader import SO101Leader, SO101LeaderConfig
            self.real = SO101Leader(SO101LeaderConfig(port=args.port, id=args.id))
            self.real.connect()

        self.root = tk.Tk()
        self.root.title("LEADER")
        self.leader_img = tk.Label(self.root)
        self.leader_img.pack()
        self.drag = MouseDrag(self, self.leader_img)
        lo, hi = scene.joint_limits_user(self.model)
        self.lo, self.hi = lo, hi
        self.sliders = []
        for name, a, b in zip(scene.JOINTS, lo, hi):
            s = tk.Scale(self.root, label=name, from_=a, to=b, orient="horizontal",
                         length=400, resolution=0.1, takefocus=0)
            s.pack()
            self.sliders.append(s)
        tk.Label(self.root, text="A/D pan  W/S lift  I/K elbow  J/L wrist  U/O roll  N/M close/open\n"
                 "Left-drag a link to move it, right-drag to orbit, scroll to roll\n"
                 "R record/save   F save miss   X discard   Space new scene").pack()

        self.win = tk.Toplevel(self.root)
        self.win.title("FOLLOWER")
        self.views = [tk.Label(self.win) for _ in scene.CAMERAS]
        for i, v in enumerate(self.views):
            v.grid(row=0, column=i)
        self.status = tk.Label(self.win, font=("TkDefaultFont", 14))
        self.status.grid(row=1, column=0, columnspan=2)

        self.root.bind_all("<KeyPress>", self.press)
        self.root.bind_all("<KeyRelease>", self.release)
        self.root.protocol("WM_DELETE_WINDOW", self.close)
        self.win.protocol("WM_DELETE_WINDOW", self.close)
        self.new_scene()
        self.deadline = time.perf_counter()
        self.tick()

    def press(self, e):
        k = e.keysym.lower()
        if k in self.released:  # Linux auto-repeat sends release+press pairs
            self.root.after_cancel(self.released.pop(k))
        first = k not in self.held
        self.held.add(k)
        if not first:
            return
        if k == "r":
            # start -> stop (frames frozen) -> save as OK
            if self.frames is None:
                self.review = False
                self.toggle_record()
            elif self.labeling and not self.review:
                self.review = True
            else:
                self.toggle_record()
        elif k == "f" and self.frames is not None:
            self.toggle_record(success=False)
        elif k == "x":
            self.frames = None
            self.review = False
        elif k == "space" and self.frames is None:
            self.new_scene()

    def release(self, e):
        k = e.keysym.lower()
        self.released[k] = self.root.after(40, lambda: self.held.discard(k))

    def new_scene(self):
        home = scene.reset(self.model, self.data, self.rng)
        for s, v in zip(self.sliders, home):
            s.set(v)
        self.target = home.copy()

    def toggle_record(self, success: bool = True):
        if self.frames is None:
            self.frames = []
            return
        if self.frames:
            n = len(list(self.out.glob("episode_*.npz")))
            path = self.out / f"episode_{n:04d}.npz"
            while path.exists():
                n += 1
                path = self.out / f"episode_{n:04d}.npz"
            qpos, state, action = (np.array(x) for x in zip(*self.frames))
            np.savez_compressed(path, qpos=qpos, state=state, action=action,
                                success=success,  # the user judges: R = OK, F = miss
                                scene=json.dumps(self.config), task=self.task)
            print(f"saved {path} ({len(qpos)} frames, {'OK' if success else 'miss'})")
        self.frames = None
        self.new_scene()
        self.deadline = time.perf_counter()

    def read_leader(self):
        if self.real:
            a = self.real.get_action()
            self.target = np.array([a[f"{j}.pos"] for j in scene.JOINTS])
            for s, v in zip(self.sliders, self.target):
                s.set(v)
        else:
            # pick up mouse drags, then apply held keys
            for i, s in enumerate(self.sliders):
                if abs(s.get() - self.target[i]) > 0.06:
                    self.target[i] = s.get()
            for k in self.held & KEYS.keys():
                i, sign = KEYS[k]
                self.target[i] += sign * SPEED[i] / scene.FPS
            self.target = np.clip(self.target, self.lo, self.hi)
            self.sync_sliders()
        return self.target.astype(np.float32)

    def sync_sliders(self):
        for s, v in zip(self.sliders, self.target):
            s.set(v)
        # keep the rounded values from being read back as a mouse drag
        self.target = np.array([s.get() for s in self.sliders])

    def show(self, label, data, camera, size):
        self.renderer.update_scene(data, camera=camera)
        img = ImageTk.PhotoImage(Image.fromarray(self.renderer.render()).resize(size))
        label.configure(image=img)
        label.image = img

    def tick(self):
        action = self.read_leader()
        if self.frames is not None and not self.review:
            self.frames.append((self.data.qpos.copy(),
                                scene.from_qpos(self.model, self.data.qpos), action))
        self.data.ctrl[:] = scene.to_ctrl(self.model, action)
        for _ in range(round(1 / scene.FPS / self.model.opt.timestep)):
            mujoco.mj_step(self.model, self.data)

        self.tick_count += 1
        if self.tick_count % 2 == 0:  # draw at half rate to keep up
            for cam, view in zip(scene.CAMERAS, self.views):
                self.show(view, self.data, cam, (480, 360))
            self.ldata.qpos[:] = self.data.qpos
            for j, v in zip(scene.JOINTS, scene.to_ctrl(self.model, action)):
                self.ldata.qpos[self.model.joint(j).qposadr[0]] = v
            mujoco.mj_forward(self.model, self.ldata)
            self.show(self.leader_img, self.ldata, self.drag.cam, (640, 480))
            self.drag.remember_view(self.renderer)
            rec = f"● REC {len(self.frames)} frames (R to {'stop' if self.labeling else 'save'})" if self.frames is not None else "idle (R to record)"
            if self.frames is not None and self.review:
                rec = f"STOPPED {len(self.frames)} frames: R = OK, F = miss, X = discard"
            win = "   cube in box ✔" if scene.cube_in_box(self.model, self.data) else ""
            self.status.configure(text=rec + win)

        self.deadline = max(self.deadline + 1 / scene.FPS, time.perf_counter())
        self.root.after(int(1000 * (self.deadline - time.perf_counter())), self.tick)

    def close(self):
        if self.real:
            self.real.disconnect()
        self.root.destroy()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out", default=None, help="output folder for recorded .npz episodes (defaults to <cache>/raw_episodes)")
    p.add_argument("--port")
    p.add_argument("--id", default="my_leader")
    p.add_argument("--task", default=None, help="override language instruction (defaults to scene_task.txt)")
    p.add_argument("--label", action="store_true", help="optional: after stopping, choose OK or miss for each episode")
    args = p.parse_args()
    if args.out is None:
        args.out = str(objects.default_raw_dir())
    print(f"Episodes: {args.out}")
    App(args).root.mainloop()

if __name__ == "__main__":
    main()
