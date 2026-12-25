"""Backdrive the simulated leader arm with the mouse.

Left-drag a link: it follows the cursor, moving only the joints between it and
the base. Right-drag: orbit the view. Scroll: wrist roll. Shift+scroll: pitch.
"""
import mujoco
import numpy as np

import sys
from pathlib import Path
_SRC_DIR = str(Path(__file__).resolve().parent)
if _SRC_DIR not in sys.path:
    sys.path.insert(0, _SRC_DIR)

import scene

W, H = 640, 480
# clicked body -> joint indices that may move
CHAIN = {"shoulder": [0], "upper_arm": [0, 1], "lower_arm": [0, 1, 2],
         "wrist": [0, 1, 2, 3], "gripper": [0, 1, 2], "moving_jaw_so101_v1": [5]}


class MouseDrag:
    def __init__(self, app, widget):
        self.app, self.model = app, app.model
        self.data = mujoco.MjData(self.model)  # scratch pose for picking and IK
        self.cam = mujoco.MjvCamera()
        self.cam.lookat[:] = [0.18, 0, 0.08]
        self.cam.distance, self.cam.azimuth, self.cam.elevation = 0.75, 130, -28
        self.grab = self.orbit = None
        widget.bind("<ButtonPress-1>", self.press)
        widget.bind("<B1-Motion>", self.move)
        widget.bind("<ButtonRelease-1>", lambda e: setattr(self, "grab", None))
        for b in (2, 3):  # right button is 2 on macOS
            widget.bind(f"<ButtonPress-{b}>", lambda e: setattr(self, "orbit", (e.x, e.y)))
            widget.bind(f"<B{b}-Motion>", self.rotate_view)
        widget.bind("<MouseWheel>", lambda e: self.scroll(e, np.sign(e.delta)))
        widget.bind("<Button-4>", lambda e: self.scroll(e, 1))
        widget.bind("<Button-5>", lambda e: self.scroll(e, -1))

    def pose(self):
        """Put the scratch data at the current leader pose."""
        d = self.data
        d.qpos[:] = self.app.data.qpos
        for j, v in zip(scene.JOINTS, scene.to_ctrl(self.model, self.app.target)):
            d.qpos[self.model.joint(j).qposadr[0]] = v
        mujoco.mj_forward(self.model, d)

    def ray(self, x, y):
        """World ray through pixel (x, y), using the last rendered camera."""
        pos, fwd, up = self.view
        right = np.cross(fwd, up)
        t = np.tan(np.deg2rad(self.model.vis.global_.fovy) / 2)
        u, v = (2 * x / W - 1) * t * W / H, (1 - 2 * y / H) * t
        d = fwd + u * right + v * up
        return pos.copy(), d / np.linalg.norm(d)

    def remember_view(self, renderer):
        a, b = renderer.scene.camera
        self.view = tuple((np.array(getattr(a, k)) + np.array(getattr(b, k))) / 2
                          for k in ("pos", "forward", "up"))

    def press(self, e):
        if self.app.real:
            return
        self.pose()
        origin, direction = self.ray(e.x, e.y)
        group = np.array([0, 0, 1, 0, 0, 0], dtype=np.uint8)  # visual meshes
        geomid = np.array([-1], dtype=np.int32)
        dist = mujoco.mj_ray(self.model, self.data, origin, direction,
                             group, 0, -1, geomid)
        if dist < 0 or geomid[0] < 0:
            return
        body = self.model.geom_bodyid[geomid[0]]
        name = self.model.body(body).name
        if name not in CHAIN:
            return
        hit = origin + dist * direction
        local = self.data.xmat[body].reshape(3, 3).T @ (hit - self.data.xpos[body])
        normal = self.view[1].copy()
        self.grab = (body, name, local, hit, normal)

    def move(self, e):
        if not self.grab:
            return
        body, name, local, hit, normal = self.grab
        origin, direction = self.ray(e.x, e.y)
        goal = origin + direction * ((hit - origin) @ normal / (direction @ normal))
        dofs = [self.model.joint(j).dofadr[0] for j in scene.JOINTS]
        # M maps the free joints onto all six. Holding the gripper keeps its
        # pitch level: the wrist counter-rotates against lift and elbow.
        free = CHAIN[name]
        M = np.zeros((6, len(free)))
        M[free, range(len(free))] = 1
        if name == "gripper":
            M[3, [1, 2]] = -1
        lo, hi = self.model.actuator_ctrlrange.T
        jac = np.zeros((3, self.model.nv))
        for _ in range(5):
            self.pose()
            point = self.data.xpos[body] + self.data.xmat[body].reshape(3, 3) @ local
            mujoco.mj_jac(self.model, self.data, jac, None, point, body)
            J = jac[:, dofs] @ M
            step = J.T @ np.linalg.solve(J @ J.T + 4e-4 * np.eye(3), goal - point)
            q = scene.to_ctrl(self.model, self.app.target)
            q = np.clip(q + M @ np.clip(step, -0.1, 0.1), lo, hi)
            user = np.rad2deg(q)
            user[5] = 100 * (q[5] - lo[5]) / (hi[5] - lo[5])
            self.app.target = user
        self.app.sync_sliders()

    def rotate_view(self, e):
        x, y = self.orbit
        self.cam.azimuth -= (e.x - x) * 0.4
        self.cam.elevation = float(np.clip(self.cam.elevation - (e.y - y) * 0.4, -89, -5))
        self.orbit = (e.x, e.y)

    def scroll(self, e, sign):
        if self.app.real:
            return
        i = 3 if e.state & 1 else 4  # Shift -> wrist pitch, else roll
        self.app.target[i] = np.clip(self.app.target[i] + 5 * sign,
                                     self.app.lo[i], self.app.hi[i])
        self.app.sync_sliders()