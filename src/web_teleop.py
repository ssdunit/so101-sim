"""Web-based SO-101 leader/follower teleop server + local PC follower window.

  pip install fastapi "uvicorn[standard]" python-multipart
  python src/web_teleop.py
  python src/web_teleop.py --no-window   # optional headless mode
"""
import argparse
import asyncio
import base64
import io
import json
import queue
import signal
import socket
import struct
import threading
import time
import tkinter as tk
from contextlib import asynccontextmanager
from pathlib import Path

import mujoco
import numpy as np
import uvicorn
from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from PIL import Image, ImageTk

import sys
from pathlib import Path
_SRC_DIR = str(Path(__file__).resolve().parent)
if _SRC_DIR not in sys.path:
    sys.path.insert(0, _SRC_DIR)

import objects
import scene
from editor import make_router

W, H = scene.WIDTH, scene.HEIGHT
LEADER_W, LEADER_H = 960, 720
LOCAL_VIEW_SIZE = (480, 360)
WEB_FOLLOWER_HD = (480, 360)
WEB_FOLLOWER_FAST = (320, 240)
CHAIN = {
    "shoulder": [0],
    "upper_arm": [0, 1],
    "lower_arm": [0, 1, 2],
    "wrist": [0, 1, 2, 3],
    "gripper": [0, 1, 2],
    "moving_jaw_so101_v1": [5],
}
SPEED = [45, 45, 45, 60, 90, 70]

READY_POSE = np.array([0.0, -90.0, 90.0, 70.0, 0.0, 10.0], dtype=float)
SLIDE_SPEED = 65.0
FLOOR_CLEARANCE = 0.003


def get_lan_ip():
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
            s.connect(("8.8.8.8", 80))
            return s.getsockname()[0]
    except OSError:
        return "127.0.0.1"


def encode_jpeg_bytes(img: Image.Image, size=None, quality=82, subsampling=1) -> bytes:
    if size is not None:
        img = img.resize(size, Image.Resampling.BILINEAR)
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=quality, subsampling=subsampling)
    return buf.getvalue()


def pack_binary_frame(meta: dict, leader: bytes, front: bytes = b"", wrist: bytes = b"") -> bytes:
    meta_b = json.dumps(meta, separators=(",", ":")).encode("utf-8")
    header = struct.pack("<IIII", len(meta_b), len(leader), len(front), len(wrist))
    return header + meta_b + leader + front + wrist


class SimServer:
    def __init__(self, out_dir: str):
        self.out = Path(out_dir)
        self.out.mkdir(parents=True, exist_ok=True)
        self.config = objects.load_config()
        self.task = objects.load_task()
        self.model = scene.build_model(self.config)
        self.data = mujoco.MjData(self.model)
        self.scratch = mujoco.MjData(self.model)
        self.renderer = None
        self.leader_renderer = None
        self.rng = np.random.default_rng()

        self.gripper_id = self.model.body("gripper").id
        self.jaw_id = self.model.body("moving_jaw_so101_v1").id
        self.tip_offsets = np.array([
            [-0.014, 0.0, -0.103],
            [0.014, 0.0, -0.103],
            [0.0, 0.0, -0.103],
            [0.0, 0.0, -0.050],
        ])

        self.lo, self.hi = scene.joint_limits_user(self.model)
        self.target = np.zeros(6, dtype=float)
        self.ready_pose = np.clip(READY_POSE.copy(), self.lo, self.hi)
        self.slide = None
        self.held_joints = {}
        self.frames = None
        self.review = False
        self.labeling = False
        self.tick_count = 0
        self.last_saved = ""

        self.debug_pads = False
        self.hd_stream = True
        self.web_cams_visible = True
        self.vis_opt = mujoco.MjvOption()
        self.apply_debug_vis()

        self.cam = mujoco.MjvCamera()
        self.reset_camera()
        self.view = None
        self.drag_mode = None
        self.grab = None
        self.orbit_last = None
        self.active_link = ""

        self.new_scene()

    def start_renderer(self):
        self.renderer = mujoco.Renderer(self.model, H, W)
        self.leader_renderer = mujoco.Renderer(self.model, LEADER_H, LEADER_W)
        self.leader_renderer.update_scene(self.data, camera=self.cam, scene_option=self.vis_opt)
        self.remember_view()

    def close_renderer(self):
        if self.leader_renderer is not None:
            self.leader_renderer.close()
            self.leader_renderer = None
        if self.renderer is not None:
            self.renderer.close()
            self.renderer = None

    def apply_scene(self, config):
        if self.frames is not None:
            return
        self.pointer_up()
        had_renderer = self.renderer is not None
        self.close_renderer()
        self.config = config
        self.model = scene.build_model(config)
        self.data = mujoco.MjData(self.model)
        self.scratch = mujoco.MjData(self.model)
        self.lo, self.hi = scene.joint_limits_user(self.model)
        self.gripper_id = self.model.body("gripper").id
        self.jaw_id = self.model.body("moving_jaw_so101_v1").id
        self.new_scene()
        if had_renderer:
            self.start_renderer()
        self.last_saved = "Scene updated"

    def apply_debug_vis(self):
        v = 1 if self.debug_pads else 0
        self.vis_opt.geomgroup[3] = v
        self.vis_opt.flags[mujoco.mjtVisFlag.mjVIS_CONTACTPOINT] = v

    def reset_camera(self):
        self.cam.lookat[:] = [0.18, 0.0, 0.08]
        self.cam.distance = 0.75
        self.cam.azimuth = 130.0
        self.cam.elevation = -28.0

    def focus_cube(self):
        target = scene.primary_object_name(self.model)
        if not target:
            return
        p = self.data.body(target).xpos
        self.cam.lookat[:] = [float(p[0]), float(p[1]), max(0.03, float(p[2]) + 0.02)]
        self.cam.distance = 0.28
        self.cam.elevation = -24.0

    def new_scene(self):
        home = scene.reset(self.model, self.data, self.rng)
        self.target = home.copy()
        self.slide = None
        self.held_joints.clear()

    def start_slide(self, goal):
        self.pointer_up()
        self.held_joints.clear()
        goal = np.clip(np.asarray(goal, dtype=float), self.lo, self.hi)
        start = scene.from_qpos(self.model, self.data.qpos).astype(float)
        self.target = start.copy()
        max_delta = float(np.max(np.abs(goal - start)))
        if max_delta < 0.2:
            self.target = goal.copy()
            self.slide = None
            return
        duration = float(np.clip(max_delta / SLIDE_SPEED, 0.35, 1.5))
        self.slide = (start, goal, 0.0, duration)

    def pose_scratch(self, q_rad=None, full=True):
        d = self.scratch
        d.qpos[:] = self.data.qpos
        vals = scene.to_ctrl(self.model, self.target) if q_rad is None else q_rad
        for j, v in zip(scene.JOINTS, vals):
            d.qpos[self.model.joint(j).qposadr[0]] = v
        if full:
            mujoco.mj_forward(self.model, d)
        else:
            mujoco.mj_kinematics(self.model, d)

    def min_tip_z(self, d):
        g_pos = d.xpos[self.gripper_id]
        g_mat = d.xmat[self.gripper_id].reshape(3, 3)
        world_tips = g_pos + self.tip_offsets @ g_mat.T
        return float(min(world_tips[:, 2].min(), g_pos[2], d.xpos[self.jaw_id][2]))

    def remember_view(self, renderer=None):
        r = renderer if renderer is not None else (self.leader_renderer if self.leader_renderer is not None else self.renderer)
        a, b = r.scene.camera
        self.view = tuple(
            (np.array(getattr(a, k)) + np.array(getattr(b, k))) / 2
            for k in ("pos", "forward", "up")
        )

    def ray(self, nx: float, ny: float):
        pos, fwd, up = self.view
        right = np.cross(fwd, up)
        t = np.tan(np.deg2rad(self.model.vis.global_.fovy) / 2)
        u = (2.0 * nx - 1.0) * t * (W / H)
        v = (1.0 - 2.0 * ny) * t
        d = fwd + u * right + v * up
        return pos.copy(), d / np.linalg.norm(d)

    def pointer_down(self, nx: float, ny: float, button: int, pointer_type: str = "mouse"):
        if self.view is None:
            return
        if button != 0:
            self.drag_mode = "orbit"
            self.orbit_last = (nx, ny)
            self.active_link = ""
            return

        origin, direction = self.ray(nx, ny)
        group = np.array([0, 0, 1, 0, 0, 0], dtype=np.uint8)
        geomid = np.array([-1], dtype=np.int32)
        dist = mujoco.mj_ray(self.model, self.data, origin, direction, group, 0, -1, geomid)
        if dist >= 0 and geomid[0] >= 0:
            body = int(self.model.geom_bodyid[geomid[0]])
            name = self.model.body(body).name
            if name in CHAIN:
                hit = origin + dist * direction
                local = self.data.xmat[body].reshape(3, 3).T @ (hit - self.data.xpos[body])
                normal = self.view[1].copy()
                actual = scene.from_qpos(self.model, self.data.qpos)
                sync_idx = list(CHAIN[name])
                if name == "gripper" and 3 not in sync_idx:
                    sync_idx.append(3)
                for idx in sync_idx:
                    self.target[idx] = float(actual[idx])
                self.grab = {
                    "body": body,
                    "name": name,
                    "local": local,
                    "hit": hit,
                    "normal": normal,
                    "ptype": pointer_type,
                    "filtered_goal": hit.copy(),
                }
                self.drag_mode = "ik"
                self.active_link = name
                self.slide = None
                return

        self.drag_mode = "orbit"
        self.orbit_last = (nx, ny)
        self.active_link = ""

    def pointer_move(self, nx: float, ny: float, pointer_type: str = "mouse"):
        if self.drag_mode == "orbit" and self.orbit_last is not None:
            lx, ly = self.orbit_last
            self.cam.azimuth -= (nx - lx) * W * 0.4
            self.cam.elevation = float(np.clip(self.cam.elevation - (ny - ly) * H * 0.4, -89, -5))
            self.orbit_last = (nx, ny)
            return

        if self.drag_mode != "ik" or not self.grab or self.view is None:
            return

        g = self.grab
        body, name, local, hit, normal = g["body"], g["name"], g["local"], g["hit"], g["normal"]
        origin, direction = self.ray(nx, ny)
        denom = float(direction @ normal)
        if abs(denom) < 1e-4:
            return
        raw_goal = origin + direction * (((hit - origin) @ normal) / denom)

        is_touch = (pointer_type == "touch" or g["ptype"] == "touch")
        if is_touch:
            delta = raw_goal - g["filtered_goal"]
            dist_m = float(np.linalg.norm(delta))
            if dist_m < 0.0015:
                return
            alpha = float(np.clip(0.28 + dist_m * 10.0, 0.28, 0.78))
            g["filtered_goal"] = g["filtered_goal"] + alpha * delta
            goal = g["filtered_goal"]
            damping = 1.5e-3
            max_step = 0.08
        else:
            g["filtered_goal"] = raw_goal
            goal = raw_goal
            damping = 1.0e-3
            max_step = 0.10

        dofs = [self.model.joint(j).dofadr[0] for j in scene.JOINTS]
        free = CHAIN[name]
        M = np.zeros((6, len(free)))
        M[free, range(len(free))] = 1
        if name == "gripper":
            M[3, [1, 2]] = -1
        lo, hi = self.model.actuator_ctrlrange.T
        jac = np.zeros((3, self.model.nv))
        for _ in range(5):
            self.pose_scratch(full=True)
            cur_z = self.min_tip_z(self.scratch)
            point = self.scratch.xpos[body] + self.scratch.xmat[body].reshape(3, 3) @ local

            eff_goal = goal.copy()
            # Push goal Z gently above table instead of freezing the arm when near the floor
            if name != "moving_jaw_so101_v1" and cur_z < FLOOR_CLEARANCE:
                eff_goal[2] = max(eff_goal[2], point[2] + (FLOOR_CLEARANCE - cur_z) + 0.002)

            err = eff_goal - point
            if is_touch and float(np.linalg.norm(err)) < 0.001:
                break

            mujoco.mj_jac(self.model, self.scratch, jac, None, point, body)
            J = jac[:, dofs] @ M
            step = J.T @ np.linalg.solve(J @ J.T + damping * np.eye(3), err)
            q_old = scene.to_ctrl(self.model, self.target)
            dq = M @ np.clip(step, -max_step, max_step)

            q_next = np.clip(q_old + dq, lo, hi)
            if name != "moving_jaw_so101_v1":
                self.pose_scratch(q_next, full=False)
                try_z = self.min_tip_z(self.scratch)
                # Only damp downward plunges into the table; never lock horizontal/upward motion
                if try_z < FLOOR_CLEARANCE and try_z < cur_z - 0.002:
                    q_next = np.clip(q_old + 0.35 * dq, lo, hi)

            user = np.rad2deg(q_next)
            user[5] = 100 * (q_next[5] - lo[5]) / (hi[5] - lo[5])
            self.target = user

    def pointer_up(self):
        self.drag_mode = None
        self.grab = None
        self.orbit_last = None
        self.active_link = ""

    def zoom(self, factor: float):
        self.cam.distance = float(np.clip(self.cam.distance * factor, 0.14, 1.80))

    def pan(self, dnx: float, dny: float):
        if self.view is None:
            return
        _, fwd, up = self.view
        right = np.cross(fwd, up)
        scale = self.cam.distance * 0.9
        self.cam.lookat[:] += (-dnx * right + dny * up) * scale
        self.cam.lookat[2] = float(np.clip(self.cam.lookat[2], 0.0, 0.6))

    def set_joint(self, idx: int, value: float):
        if 0 <= idx < 6:
            self.slide = None
            self.target[idx] = float(np.clip(value, self.lo[idx], self.hi[idx]))

    def nudge_joint(self, idx: int, delta: float):
        if 0 <= idx < 6:
            self.slide = None
            self.target[idx] = float(np.clip(self.target[idx] + delta, self.lo[idx], self.hi[idx]))

    def toggle_record(self, success: bool = True):
        if self.frames is None:
            self.frames = []
            self.last_saved = ""
            return
        if self.frames:
            n = len(list(self.out.glob("episode_*.npz")))
            path = self.out / f"episode_{n:04d}.npz"
            while path.exists():
                n += 1
                path = self.out / f"episode_{n:04d}.npz"
            qpos, state, action = (np.array(x) for x in zip(*self.frames))
            np.savez_compressed(path, qpos=qpos, state=state, action=action, success=success,
                                scene=json.dumps(self.config), task=self.task)
            self.last_saved = f"Saved {path.name} ({len(qpos)}f, {'OK' if success else 'miss'})"
            print(self.last_saved)
        self.frames = None
        self.new_scene()

    def handle_command(self, msg: dict):
        t = msg.get("type")
        if t == "apply_scene":
            self.apply_scene(msg["config"])
        elif t == "pointer_down":
            self.pointer_down(msg["nx"], msg["ny"], msg.get("button", 0), msg.get("pointer_type", "mouse"))
        elif t == "pointer_move":
            self.pointer_move(msg["nx"], msg["ny"], msg.get("pointer_type", "mouse"))
        elif t == "pointer_up":
            self.pointer_up()
        elif t == "client_disconnect":
            self.pointer_up()
            self.held_joints.clear()
        elif t == "zoom":
            self.zoom(float(msg["factor"]))
        elif t == "pan":
            self.pan(float(msg["dnx"]), float(msg["dny"]))
        elif t == "set_joint":
            self.set_joint(int(msg["joint"]), float(msg["value"]))
        elif t == "nudge_joint":
            self.nudge_joint(int(msg["joint"]), float(msg["delta"]))
        elif t == "hold_joint":
            d = int(msg["dir"])
            if d != 0:
                self.slide = None
            self.held_joints[int(msg["joint"])] = d
        elif t == "slide_ready":
            self.start_slide(self.ready_pose)
        elif t == "save_ready":
            self.ready_pose = scene.from_qpos(self.model, self.data.qpos).astype(float)
            vals = [round(float(x), 1) for x in self.ready_pose]
            self.last_saved = "Ready pose saved"
            print(f"READY_POSE = np.array({vals}, dtype=float)")
        elif t == "record":
            # start -> stop (frames frozen) -> save as OK
            if self.frames is None:
                self.review = False
                self.toggle_record()
            elif self.labeling and not self.review:
                self.review = True
            else:
                self.toggle_record()
        elif t == "record_miss" and self.frames is not None:
            self.toggle_record(success=False)
        elif t == "discard":
            self.frames = None
            self.last_saved = "Discarded"
        elif t == "new_scene" and self.frames is None:
            self.new_scene()
        elif t == "toggle_debug":
            self.debug_pads = not self.debug_pads
            self.apply_debug_vis()
        elif t == "focus_cube":
            self.focus_cube()
        elif t == "reset_cam":
            self.reset_camera()
        elif t == "set_quality":
            self.hd_stream = (msg.get("mode", "hd") != "fast")
        elif t == "toggle_quality":
            self.hd_stream = not self.hd_stream
        elif t == "set_cams":
            self.web_cams_visible = bool(msg.get("visible", True))
        elif t == "set_task":
            self.task = objects.save_task(str(msg.get("task", "")))
        elif t == "reset_default_env":
            if self.frames is None:
                cfg = objects.save_config(objects.DEFAULT)
                self.task = objects.save_task(objects.DEFAULT_TASK)
                self.apply_scene(cfg)
                self.last_saved = "Reset to default (cube + box)"

    def cube_jaw_contacts(self):
        target = scene.primary_object_name(self.model)
        if not target:
            return False, False, 0.0
        fixed = moving = False
        for i in range(self.data.ncon):
            c = self.data.contact[i]
            b1 = self.model.body(self.model.geom_bodyid[c.geom1]).name
            b2 = self.model.body(self.model.geom_bodyid[c.geom2]).name
            pair = {b1, b2}
            if target in pair:
                if "gripper" in pair:
                    fixed = True
                if "moving_jaw_so101_v1" in pair:
                    moving = True
        return fixed, moving, float(self.data.body(target).xpos[2])

    def step(self):
        if self.slide is not None:
            start, goal, elapsed, duration = self.slide
            elapsed += 1.0 / scene.FPS
            u = min(1.0, elapsed / duration)
            s = 0.5 * (1.0 - np.cos(np.pi * u))
            self.target = start + s * (goal - start)
            if u >= 1.0:
                self.target = goal.copy()
                self.slide = None
            else:
                self.slide = (start, goal, elapsed, duration)
        else:
            for idx, sign in list(self.held_joints.items()):
                if sign != 0:
                    self.target[idx] += sign * SPEED[idx] / scene.FPS
        self.target = np.clip(self.target, self.lo, self.hi)

        action = self.target.astype(np.float32)
        if self.frames is not None and not self.review:
            self.frames.append((
                self.data.qpos.copy(),
                scene.from_qpos(self.model, self.data.qpos),
                action,
            ))

        self.data.ctrl[:] = scene.to_ctrl(self.model, action)
        for _ in range(round(1 / scene.FPS / self.model.opt.timestep)):
            mujoco.mj_step(self.model, self.data)
        self.tick_count += 1

    def render_all(self, include_web: bool, include_local: bool = True):
        cam_pils = {}
        cams_bytes = {"front": b"", "wrist": b""}
        need_cams = include_local or (include_web and self.web_cams_visible)
        if need_cams:
            cam_size = WEB_FOLLOWER_HD if self.hd_stream else WEB_FOLLOWER_FAST
            cam_q = 78 if self.hd_stream else 58
            cam_sub = 1 if self.hd_stream else 2
            for cam in scene.CAMERAS:
                self.renderer.update_scene(self.data, camera=cam, scene_option=self.vis_opt)
                pil_img = Image.fromarray(self.renderer.render())
                if include_local:
                    cam_pils[cam] = pil_img
                if include_web and self.web_cams_visible:
                    cams_bytes[cam] = encode_jpeg_bytes(pil_img, size=cam_size, quality=cam_q, subsampling=cam_sub)

        f_hit, m_hit, cz = self.cube_jaw_contacts()
        status = {
            "recording": self.frames is not None,
            "review": self.frames is not None and self.review,
            "labeling": self.labeling,
            "frames": len(self.frames) if self.frames is not None else 0,
            "pads": [f_hit, m_hit],
            "cube_z": round(cz, 3),
            "gripped": bool(f_hit and m_hit and cz > 0.018),
            "in_box": scene.cube_in_box(self.model, self.data),
            "debug_pads": self.debug_pads,
            "hd_stream": self.hd_stream,
            "sliding": self.slide is not None,
            "active_link": self.active_link,
            "last_saved": self.last_saved,
            "task": self.task,
        }

        payload = None
        if include_web:
            use_hd = self.hd_stream and self.leader_renderer is not None
            lr = self.leader_renderer if use_hd else self.renderer
            lr.update_scene(self.data, camera=self.cam, scene_option=self.vis_opt)
            self.remember_view(lr)
            leader_bytes = encode_jpeg_bytes(
                Image.fromarray(lr.render()),
                quality=84 if use_hd else 62,
                subsampling=1 if use_hd else 2,
            )
            meta = {
                "target": [round(float(x), 1) for x in self.target],
                **status,
            }
            payload = pack_binary_frame(meta, leader_bytes, cams_bytes["front"], cams_bytes["wrist"])

        return cam_pils, status, payload


# --- Thread-safe bridge between main thread (MuJoCo + Tk) and Uvicorn thread ---
sim: SimServer | None = None
cmd_queue: queue.SimpleQueue = queue.SimpleQueue()
clients: set[WebSocket] = set()
frame_lock = threading.Lock()
latest_payload: dict | None = None
latest_seq = 0
server_loop: asyncio.AbstractEventLoop | None = None
frame_event: asyncio.Event | None = None


def publish_payload(payload: dict):
    global latest_payload, latest_seq
    with frame_lock:
        latest_payload = payload
        latest_seq += 1
    if server_loop is not None and frame_event is not None:
        server_loop.call_soon_threadsafe(frame_event.set)


async def _safe_close(ws: WebSocket):
    try:
        await asyncio.wait_for(ws.close(), timeout=0.5)
    except Exception:
        pass


async def _send_one(ws: WebSocket, payload: bytes) -> WebSocket | None:
    try:
        await asyncio.wait_for(ws.send_bytes(payload), timeout=0.5)
        return None
    except Exception:
        return ws


async def broadcaster():
    last_sent = -1
    try:
        while True:
            await frame_event.wait()
            frame_event.clear()
            with frame_lock:
                seq, payload = latest_seq, latest_payload
            if payload is None or seq == last_sent or not clients:
                continue
            last_sent = seq
            active = list(clients)
            results = await asyncio.gather(*(_send_one(ws, payload) for ws in active))
            for dead_ws in results:
                if dead_ws is not None:
                    clients.discard(dead_ws)
                    asyncio.create_task(_safe_close(dead_ws))
    except asyncio.CancelledError:
        pass


@asynccontextmanager
async def lifespan(_app: FastAPI):
    global server_loop, frame_event
    server_loop = asyncio.get_running_loop()
    frame_event = asyncio.Event()
    task = asyncio.create_task(broadcaster())
    try:
        yield
    finally:
        task.cancel()
        await task


app = FastAPI(lifespan=lifespan)
app.mount("/static/teleop", StaticFiles(directory=str(objects.WEB_DIR / "teleop")), name="teleop_static")
app.mount("/static/editor", StaticFiles(directory=str(objects.WEB_DIR / "editor")), name="editor_static")
app.include_router(make_router(
    on_apply=lambda config: cmd_queue.put({"type": "apply_scene", "config": config}),
    busy=lambda: sim is not None and sim.frames is not None,
    on_task=lambda task: cmd_queue.put({"type": "set_task", "task": task})))


@app.get("/")
async def index():
    return FileResponse(objects.WEB_DIR / "teleop" / "index.html")


@app.websocket("/ws")
async def ws_endpoint(ws: WebSocket):
    await ws.accept()
    clients.add(ws)
    try:
        await asyncio.wait_for(ws.send_json({
            "type": "init",
            "joints": scene.JOINTS,
            "lo": [round(float(x), 1) for x in sim.lo],
            "hi": [round(float(x), 1) for x in sim.hi],
            "task": sim.task,
        }), timeout=1.0)
        with frame_lock:
            snap = latest_payload
        if snap is not None:
            await asyncio.wait_for(ws.send_bytes(snap), timeout=1.0)

        while True:
            msg = await ws.receive_json()
            if msg.get("type") != "apply_scene":
                cmd_queue.put(msg)
    except (WebSocketDisconnect, Exception):
        pass
    finally:
        clients.discard(ws)
        cmd_queue.put({"type": "client_disconnect"})


class BackgroundServer(uvicorn.Server):
    def install_signal_handlers(self):
        pass


class LocalFollowerWindow:
    def __init__(self, sim_server: SimServer, server: BackgroundServer, tablet_url: str):
        self.sim = sim_server
        self.server = server
        self.tablet_url = tablet_url
        self.closing = False
        self.last_key_ts = {}

        self.root = tk.Tk()
        self.root.title(f"FOLLOWER — {tablet_url}")
        self.views = [tk.Label(self.root) for _ in scene.CAMERAS]
        for i, v in enumerate(self.views):
            v.grid(row=0, column=i)
        self.status = tk.Label(self.root, font=("TkDefaultFont", 12), pady=6)
        self.status.grid(row=1, column=0, columnspan=len(scene.CAMERAS))
        tk.Label(
            self.root,
            text=f"Leader Web UI: {tablet_url}   |   Keys: H ready pose   R record/save   F save miss   X discard   Space new scene   G pads",
            fg="#555555",
        ).grid(row=2, column=0, columnspan=len(scene.CAMERAS), pady=(0, 6))

        self.root.bind_all("<KeyPress>", self.on_key)
        self.root.protocol("WM_DELETE_WINDOW", self.close)
        self.deadline = time.perf_counter()
        self.tick()

    def on_key(self, e):
        k = e.keysym.lower()
        now = time.perf_counter()
        if now - self.last_key_ts.get(k, 0.0) < 0.25:
            return
        self.last_key_ts[k] = now
        if k == "r":
            cmd_queue.put({"type": "record"})
        elif k == "f":
            cmd_queue.put({"type": "record_miss"})
        elif k == "x":
            cmd_queue.put({"type": "discard"})
        elif k == "space":
            cmd_queue.put({"type": "new_scene"})
        elif k == "g":
            cmd_queue.put({"type": "toggle_debug"})
        elif k == "h":
            cmd_queue.put({"type": "slide_ready"})

    def drain_commands(self):
        while True:
            try:
                self.sim.handle_command(cmd_queue.get_nowait())
            except queue.Empty:
                break

    def tick(self):
        if self.closing:
            return
        self.drain_commands()
        self.sim.step()

        draw_local = (self.sim.tick_count % 2 == 0)
        has_web = bool(clients)
        if draw_local or has_web:
            cam_pils, st, payload = self.sim.render_all(include_web=has_web, include_local=draw_local)
            if payload is not None:
                publish_payload(payload)
            if draw_local:
                for cam, view in zip(scene.CAMERAS, self.views):
                    tk_img = ImageTk.PhotoImage(
                        cam_pils[cam].resize(LOCAL_VIEW_SIZE, Image.Resampling.BILINEAR)
                    )
                    view.configure(image=tk_img)
                    view.image = tk_img
                rec = f"● REC {st['frames']} frames (R to {'stop' if self.sim.labeling else 'save'})" if st["recording"] else "idle (R to record)"
                if st["review"]:
                    rec = f"STOPPED {st['frames']} frames: R = OK, F = miss, X = discard"
                jaws = f"jaws: {'L' if st['pads'][0] else '-'}/{'R' if st['pads'][1] else '-'}"
                hold = "  GRIPPED" if st["gripped"] else ""
                win = "   in box ✔" if st["in_box"] else ""
                self.status.configure(
                    text=f"{rec}   |   {jaws}   z={st['cube_z']:.3f}{hold}{win}   |   web clients: {len(clients)}"
                )

        self.deadline = max(self.deadline + 1.0 / scene.FPS, time.perf_counter())
        delay = max(1, int(1000 * (self.deadline - time.perf_counter())))
        self.root.after(delay, self.tick)

    def close(self):
        if self.closing:
            return
        self.closing = True
        self.server.should_exit = True
        self.sim.close_renderer()
        try:
            self.root.destroy()
        except tk.TclError:
            pass


def run_headless(sim_server: SimServer, server: BackgroundServer):
    dt = 1.0 / scene.FPS
    deadline = time.perf_counter()
    try:
        while not server.should_exit:
            while True:
                try:
                    sim_server.handle_command(cmd_queue.get_nowait())
                except queue.Empty:
                    break
            sim_server.step()
            if clients:
                _, _, payload = sim_server.render_all(include_web=True, include_local=False)
                if payload is not None:
                    publish_payload(payload)
            deadline = max(deadline + dt, time.perf_counter())
            time.sleep(max(0.001, deadline - time.perf_counter()))
    except KeyboardInterrupt:
        pass
    finally:
        server.should_exit = True
        sim_server.close_renderer()


def main():
    global sim
    p = argparse.ArgumentParser()
    p.add_argument("--out", default=None, help="output folder for recorded .npz episodes (defaults to <cache>/raw_episodes)")
    p.add_argument("--host", default="0.0.0.0")
    p.add_argument("--port", type=int, default=8000)
    p.add_argument("--no-window", action="store_true", help="run without local FOLLOWER window")
    p.add_argument("--cache-dir", default=None, help="override cache directory for this run (or set SO101_SIM_CACHE_DIR)")
    p.add_argument("--set-cache-dir", default=None, help="persist default cache directory and exit")
    p.add_argument("--label", action="store_true", help="optional: after stopping, choose OK or miss for each episode")
    args = p.parse_args()

    if args.set_cache_dir:
        saved = objects.set_cache_dir(args.set_cache_dir)
        print(f"Cache directory set to: {saved}")
        return
    if args.cache_dir:
        import os
        target = Path(args.cache_dir).expanduser().resolve()
        target.mkdir(parents=True, exist_ok=True)
        os.environ[objects.ENV_CACHE_VAR] = str(target)
        objects.CACHE_DIR = target

    out_dir = args.out if args.out else str(objects.default_raw_dir())
    print(f"  Episodes: {out_dir}")
    sim = SimServer(out_dir)
    sim.labeling = args.label
    sim.start_renderer()

    config = uvicorn.Config(
        app,
        host=args.host,
        port=args.port,
        log_level="warning",
        ws_ping_interval=5.0,
        ws_ping_timeout=5.0,
        timeout_graceful_shutdown=1,
    )
    server = BackgroundServer(config)
    server_thread = threading.Thread(target=server.run, daemon=True)
    server_thread.start()

    while not server.started and server_thread.is_alive():
        time.sleep(0.05)
    if not server_thread.is_alive():
        sim.close_renderer()
        raise SystemExit(f"Failed to start web server on port {args.port}.")

    lan = get_lan_ip()
    tablet_url = f"http://{lan}:{args.port}"
    print(f"\n  Local:  http://127.0.0.1:{args.port}")
    print(f"  Tablet: {tablet_url}   (same Wi-Fi)\n")

    if args.no_window:
        run_headless(sim, server)
    else:
        win = LocalFollowerWindow(sim, server, tablet_url)
        signal.signal(signal.SIGINT, lambda *_: win.close())
        win.root.mainloop()

    server_thread.join(timeout=2.0)


if __name__ == "__main__":
    main()
