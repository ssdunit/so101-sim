"""Interactive MuJoCo scene editor router + standalone launcher.

  python src/web_teleop.py      # embedded at http://<ip>:8000/editor
  python src/editor.py          # standalone at http://<ip>:8001/editor
"""
import argparse
import base64
import io
import json
import math
import queue
import socket
import threading
from pathlib import Path

import mujoco
import numpy as np
import uvicorn
from fastapi import APIRouter, FastAPI, File, HTTPException, UploadFile
from fastapi.responses import FileResponse, RedirectResponse, Response
from fastapi.staticfiles import StaticFiles
from PIL import Image

import sys
from pathlib import Path
_SRC_DIR = str(Path(__file__).resolve().parent)
if _SRC_DIR not in sys.path:
    sys.path.insert(0, _SRC_DIR)

import objects
import scene

PREVIEW_W, PREVIEW_H = 960, 720


class PreviewWorker:
    """Single-thread MuJoCo preview renderer with live camera basis export."""

    def __init__(self):
        self._q: queue.Queue = queue.Queue()
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()

    def request(self, payload: dict) -> dict:
        reply_q: queue.Queue = queue.Queue(maxsize=1)
        self._q.put((payload, reply_q))
        return reply_q.get(timeout=15.0)

    def release(self):
        try:
            self.request({"op": "release"})
        except Exception:
            pass

    def _signature(self, cfg: list[dict]) -> str:
        stripped = [
            {k: v for k, v in obj.items() if k not in ("pos", "yaw", "movable", "jitter", "label")}
            for obj in cfg
        ]
        return json.dumps(stripped, sort_keys=True)

    def _cam_basis(self, model, renderer) -> dict:
        a, b = renderer.scene.camera
        pos, fwd, up = (
            (np.array(getattr(a, k)) + np.array(getattr(b, k))) / 2
            for k in ("pos", "forward", "up")
        )
        return {
            "pos": pos.tolist(),
            "forward": fwd.tolist(),
            "up": up.tolist(),
            "fovy": float(model.vis.global_.fovy),
        }

    def _loop(self):
        sig = None
        model = data = renderer = None
        cam = mujoco.MjvCamera()

        while True:
            req, reply_q = self._q.get()
            try:
                if req.get("op") == "release":
                    if renderer is not None:
                        renderer.close()
                        renderer = None
                    model = data = sig = None
                    reply_q.put({"ok": True})
                    continue

                cfg = objects.normalize_config(req.get("config", []))
                new_sig = self._signature(cfg)
                if new_sig != sig or model is None or renderer is None:
                    if renderer is not None:
                        renderer.close()
                        renderer = None
                    model = scene.build_model(cfg, all_movable=True)
                    data = mujoco.MjData(model)
                    renderer = mujoco.Renderer(model, PREVIEW_H, PREVIEW_W)
                    sig = new_sig

                mujoco.mj_resetData(model, data)
                ctrl = scene.to_ctrl(model, scene.HOME_POSE)
                for j, v in zip(scene.JOINTS, ctrl):
                    data.qpos[model.joint(j).qposadr[0]] = v
                data.ctrl[:] = ctrl

                for obj in cfg:
                    cid = obj["id"]
                    yaw = math.radians(float(obj["yaw"]))
                    quat = [math.cos(yaw / 2), 0.0, 0.0, math.sin(yaw / 2)]
                    z0 = objects.compute_base_z(obj)
                    adr = model.joint(f"{cid}_freejoint").qposadr[0]
                    data.qpos[adr:adr + 3] = [obj["pos"][0], obj["pos"][1], z0]
                    data.qpos[adr + 3:adr + 7] = quat

                mujoco.mj_forward(model, data)

                mode = req.get("cam_mode", "orbit")
                if mode in ("front", "wrist"):
                    renderer.update_scene(data, camera=mode)
                else:
                    if mode == "top":
                        cam.lookat[:] = [0.20, 0.0, 0.02]
                        cam.distance = 0.72
                        cam.azimuth = 180.0
                        cam.elevation = -88.0
                    else:
                        cam.lookat[:] = req.get("lookat", [0.20, 0.0, 0.04])
                        cam.distance = float(req.get("distance", 0.72))
                        cam.azimuth = float(req.get("azimuth", 132.0))
                        cam.elevation = float(req.get("elevation", -34.0))
                    renderer.update_scene(data, camera=cam)

                basis = self._cam_basis(model, renderer)

                if req.get("op") == "raycast":
                    reply_q.put(self._raycast(model, data, basis, req, cfg))
                    continue

                img = Image.fromarray(renderer.render())
                buf = io.BytesIO()
                img.save(buf, format="JPEG", quality=88, subsampling=0)
                reply_q.put({
                    "ok": True,
                    "image": base64.b64encode(buf.getvalue()).decode("ascii"),
                    "cam": basis,
                })
            except Exception as exc:
                reply_q.put({"ok": False, "error": str(exc)})

    def _raycast(self, model, data, basis, req, cfg) -> dict:
        pos = np.array(basis["pos"], dtype=float)
        fwd = np.array(basis["forward"], dtype=float)
        up = np.array(basis["up"], dtype=float)
        right = np.cross(fwd, up)
        t = np.tan(np.deg2rad(basis["fovy"]) / 2)
        nx, ny = float(req["nx"]), float(req["ny"])
        u = (2.0 * nx - 1.0) * t * (PREVIEW_W / PREVIEW_H)
        v = (1.0 - 2.0 * ny) * t
        d = fwd + u * right + v * up
        d /= np.linalg.norm(d)

        table_xy = None
        if abs(d[2]) > 1e-4:
            s = (0.015 - pos[2]) / d[2]
            if s > 0:
                hit_p = pos + s * d
                table_xy = [
                    round(float(np.clip(hit_p[0], -0.02, 0.42)), 4),
                    round(float(np.clip(hit_p[1], -0.34, 0.34)), 4),
                ]

        hit_id = None
        obj_ids = {o["id"] for o in cfg}
        group = np.array([1, 0, 0, 0, 0, 0], dtype=np.uint8)
        geomid = np.array([-1], dtype=np.int32)
        dist = mujoco.mj_ray(model, data, pos, d, group, 0, -1, geomid)
        if dist >= 0 and geomid[0] >= 0:
            bname = model.body(int(model.geom_bodyid[geomid[0]])).name
            if bname in obj_ids:
                hit_id = bname

        return {"ok": True, "hit_id": hit_id, "xy": table_xy, "cam": basis}


_preview = PreviewWorker()


def make_router(on_apply=None, busy=None, on_task=None) -> APIRouter:
    router = APIRouter()
    embedded = on_apply is not None

    @router.get("/editor")
    async def editor_page():
        return FileResponse(objects.WEB_DIR / "editor" / "index.html")

    @router.get("/api/editor/state")
    async def editor_state():
        return {
            "library_installed": objects.library_installed(),
            "library": objects.load_library(),
            "custom_meshes": objects.list_custom_meshes(),
            "config": objects.load_config(),
            "default_config": objects.DEFAULT,
            "task": objects.load_task(),
            "default_task": objects.DEFAULT_TASK,
            "embedded": embedded,
        }

    @router.post("/api/editor/preview")
    async def editor_preview(body: dict):
        body["op"] = "preview"
        res = _preview.request(body)
        if not res.get("ok"):
            raise HTTPException(status_code=500, detail=res.get("error", "Preview failed"))
        return res

    @router.post("/api/editor/raycast")
    async def editor_raycast(body: dict):
        body["op"] = "raycast"
        res = _preview.request(body)
        if not res.get("ok"):
            raise HTTPException(status_code=500, detail=res.get("error", "Raycast failed"))
        return res

    @router.post("/api/editor/custom_parts")
    async def build_custom_parts(body: dict):
        w = max(0.008, float(body.get("w_cm", 3.0)) / 100.0)
        d = max(0.008, float(body.get("d_cm", 3.0)) / 100.0)
        h = max(0.008, float(body.get("h_cm", 3.0)) / 100.0)
        mass = max(0.002, float(body.get("mass_g", 22.0)) / 1000.0)
        rgba = body.get("rgba", [0.35, 0.58, 0.85, 1.0])
        shape = body.get("shape", "box")
        mesh_file = body.get("mesh_file", "")
        parts = objects.make_custom_parts(shape, w, d, h, rgba, mass, mesh_file)
        return {"parts": parts, "footprint": [w, d]}

    @router.post("/api/editor/upload_mesh")
    async def upload_mesh(file: UploadFile = File(...)):
        fname = Path(file.filename or "").name
        if not fname.lower().endswith(".stl"):
            raise HTTPException(status_code=400, detail="Only .stl mesh files are supported.")
        safe = "".join(c if (c.isalnum() or c in "._-") else "_" for c in fname)
        objects.CUSTOM_ASSETS_DIR.mkdir(parents=True, exist_ok=True)
        (objects.CUSTOM_ASSETS_DIR / safe).write_bytes(await file.read())
        return {"ok": True, "filename": safe, "custom_meshes": objects.list_custom_meshes()}

    @router.post("/api/editor/apply")
    async def apply_scene(body: dict):
        if busy is not None and busy():
            raise HTTPException(status_code=409, detail="Stop recording before updating the scene.")
        cfg = objects.save_config(body.get("config", []))
        task = objects.save_task(body.get("task", objects.load_task()))
        _preview.release()
        if on_apply is not None:
            on_apply(cfg)
        if on_task is not None:
            on_task(task)
        return {"ok": True, "embedded": embedded, "count": len(cfg), "task": task}

    @router.get("/api/export")
    async def export_saved_zip():
        data = objects.export_scene_zip(objects.load_config())
        return Response(
            content=data,
            media_type="application/zip",
            headers={"Content-Disposition": 'attachment; filename="so101_scene.zip"'},
        )

    @router.post("/api/export")
    async def export_draft_zip(body: dict):
        data = objects.export_scene_zip(body.get("config"))
        return Response(
            content=data,
            media_type="application/zip",
            headers={"Content-Disposition": 'attachment; filename="so101_scene.zip"'},
        )

    return router


def _lan_ip():
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
            s.connect(("8.8.8.8", 80))
            return s.getsockname()[0]
    except OSError:
        return "127.0.0.1"


def main():
    p = argparse.ArgumentParser(description="Standalone SO-101 Scene Editor")
    p.add_argument("--host", default="0.0.0.0")
    p.add_argument("--port", type=int, default=8001)
    args = p.parse_args()

    standalone = FastAPI()
    standalone.mount("/static/editor", StaticFiles(directory=str(objects.WEB_DIR / "editor")), name="editor_static")
    standalone.include_router(make_router())

    @standalone.get("/")
    async def root_redirect():
        return RedirectResponse("/editor")

    print(f"\n  Scene Editor Local:  http://127.0.0.1:{args.port}/editor")
    print(f"  Scene Editor Tablet: http://{_lan_ip()}:{args.port}/editor\n")
    uvicorn.run(standalone, host=args.host, port=args.port, log_level="warning")


if __name__ == "__main__":
    main()
