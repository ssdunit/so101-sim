"""Object library loader, scene config I/O, and self-contained MuJoCo scene zip export.

  python objects.py                       # export so101_scene.zip from saved scene_config.json
  python objects.py --out my_scene.zip
"""
import argparse
import copy
import io
import json
import math
import os
import zipfile
from pathlib import Path

import mujoco
import numpy as np

import sys
from pathlib import Path
_SRC_DIR = str(Path(__file__).resolve().parent)
if _SRC_DIR not in sys.path:
    sys.path.insert(0, _SRC_DIR)

PKG_DIR = Path(__file__).resolve().parent
_REPO_ROOT = PKG_DIR.parent
ROOT = _REPO_ROOT if (_REPO_ROOT / "pyproject.toml").is_file() else Path.cwd()
WEB_DIR = PKG_DIR / "web" if (PKG_DIR / "web").is_dir() else ROOT / "web"
ENV_CACHE_VAR = "SO101_SIM_CACHE_DIR"
CACHE_FILE = Path.home() / ".config" / "so101-sim" / "cache_dir.txt"


def get_cache_dir() -> Path:
    env_dir = os.environ.get(ENV_CACHE_VAR, "").strip()
    if env_dir:
        return Path(env_dir).expanduser().resolve()
    if CACHE_FILE.is_file():
        saved = CACHE_FILE.read_text(encoding="utf-8").strip()
        if saved:
            return Path(saved).expanduser().resolve()
    return (Path.home() / ".cache" / "so101-sim").resolve()


def set_cache_dir(path: str | Path) -> Path:
    target = Path(path).expanduser().resolve()
    target.mkdir(parents=True, exist_ok=True)
    CACHE_FILE.parent.mkdir(parents=True, exist_ok=True)
    CACHE_FILE.write_text(str(target) + "\n", encoding="utf-8")
    os.environ[ENV_CACHE_VAR] = str(target)
    return target


CACHE_DIR = get_cache_dir()

def default_raw_dir() -> Path:
    return get_cache_dir() / "raw_episodes"


def default_dataset_dir() -> Path:
    return get_cache_dir() / "lerobot_dataset"


# Check local repo/cwd first, then cache for optional object library
_LIB_CANDIDATES = [
    Path.cwd() / "assets" / "objects",
    ROOT / "assets" / "objects",
    CACHE_DIR / "objects",
]
LIBRARY_DIR = next((p for p in _LIB_CANDIDATES if (p / "catalog.json").is_file()), _LIB_CANDIDATES[0])
CATALOG_PATH = LIBRARY_DIR / "catalog.json"
CUSTOM_ASSETS_DIR = ROOT / "custom_assets"
CONFIG_PATH = ROOT / "scene_config.json"
TASK_PATH = ROOT / "scene_task.txt"
DEFAULT_TASK = "Pick up the red cube and place it in the green box"

DEFAULT = [
    {
        "id": "cube",
        "type": "block_red",
        "label": "Red Cube",
        "swatch": "#c93b2b",
        "pos": [0.22, -0.06],
        "yaw": 0.0,
        "scale": 1.0,
        "movable": True,
        "jitter": 0.03,
        "role": "target",
        "footprint": [0.028, 0.028],
        "parts": [
            {"type": "box", "size": [0.014, 0.014, 0.014], "pos": [0, 0, 0.014],
             "rgba": [0.80, 0.23, 0.17, 1.0], "mass": 0.024},
        ],
    },
    {
        "id": "box",
        "type": "box_tray",
        "label": "Drop Box",
        "swatch": "#2e7d4f",
        "pos": [0.22, 0.10],
        "yaw": 0.0,
        "scale": 1.0,
        "movable": False,
        "jitter": 0.0,
        "role": "box",
        "footprint": [0.110, 0.110],
        "parts": [
            {"type": "box", "size": [0.055, 0.055, 0.003], "pos": [0, 0, 0.003],
             "rgba": [0.20, 0.52, 0.34, 1.0], "mass": 0.08},
            {"type": "box", "size": [0.055, 0.004, 0.016], "pos": [0, 0.051, 0.022],
             "rgba": [0.24, 0.60, 0.39, 1.0], "mass": 0.03},
            {"type": "box", "size": [0.055, 0.004, 0.016], "pos": [0, -0.051, 0.022],
             "rgba": [0.24, 0.60, 0.39, 1.0], "mass": 0.03},
            {"type": "box", "size": [0.004, 0.047, 0.016], "pos": [0.051, 0, 0.022],
             "rgba": [0.24, 0.60, 0.39, 1.0], "mass": 0.03},
            {"type": "box", "size": [0.004, 0.047, 0.016], "pos": [-0.051, 0, 0.022],
             "rgba": [0.24, 0.60, 0.39, 1.0], "mass": 0.03},
        ],
    },
]

GEOM_MAP = {
    "box": mujoco.mjtGeom.mjGEOM_BOX,
    "cylinder": mujoco.mjtGeom.mjGEOM_CYLINDER,
    "sphere": mujoco.mjtGeom.mjGEOM_SPHERE,
    "capsule": mujoco.mjtGeom.mjGEOM_CAPSULE,
    "ellipsoid": mujoco.mjtGeom.mjGEOM_ELLIPSOID,
    "mesh": mujoco.mjtGeom.mjGEOM_MESH,
}


def _find_catalog() -> Path | None:
    for base in (Path.cwd() / "assets" / "objects", ROOT / "assets" / "objects", CACHE_DIR / "objects"):
        cat = base / "catalog.json"
        if cat.is_file():
            return cat
    return None


def library_installed() -> bool:
    return _find_catalog() is not None


def load_library() -> list[dict]:
    cat = _find_catalog()
    if cat is None:
        return []
    try:
        data = json.loads(cat.read_text(encoding="utf-8"))
        return data if isinstance(data, list) else []
    except Exception:
        return []


def list_custom_meshes() -> list[str]:
    if not CUSTOM_ASSETS_DIR.is_dir():
        return []
    return sorted(p.name for p in CUSTOM_ASSETS_DIR.glob("*.stl"))


def load_config(path: Path | None = None) -> list[dict]:
    p = path or CONFIG_PATH
    if p.is_file():
        try:
            data = json.loads(p.read_text(encoding="utf-8"))
            if isinstance(data, list):
                return normalize_config(data)
        except Exception:
            pass
    return copy.deepcopy(DEFAULT)


def save_config(config: list[dict], path: Path | None = None) -> list[dict]:
    norm = normalize_config(config)
    p = path or CONFIG_PATH
    p.write_text(json.dumps(norm, indent=2) + "\n", encoding="utf-8")
    return norm


def load_task(path: Path | None = None) -> str:
    p = path or TASK_PATH
    if p.is_file():
        txt = p.read_text(encoding="utf-8").strip()
        if txt:
            return txt
    return DEFAULT_TASK


def save_task(task: str, path: Path | None = None) -> str:
    clean = (task or "").strip() or DEFAULT_TASK
    p = path or TASK_PATH
    p.write_text(clean + "\n", encoding="utf-8")
    return clean


def _quat_to_mat(q) -> np.ndarray:
    w, x, y, z = q
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
    ], dtype=float)


def compute_base_z(obj: dict) -> float:
    scale = float(obj.get("scale", 1.0))
    lowest = float("inf")
    for p in obj.get("parts", []):
        ptype = p.get("type", "box")
        pos = np.array(p.get("pos", [0.0, 0.0, 0.0]), dtype=float) * scale
        size = np.array(p.get("size", [0.015, 0.015, 0.015]), dtype=float) * scale
        R = _quat_to_mat(p.get("quat", [1.0, 0.0, 0.0, 0.0]))
        if ptype in ("box", "ellipsoid"):
            hz = float(np.abs(R[2, :]) @ size[:3])
        elif ptype == "sphere":
            hz = float(size[0])
        elif ptype == "cylinder":
            r, hh = float(size[0]), float(size[1])
            az = abs(float(R[2, 2]))
            hz = hh * az + r * math.sqrt(max(0.0, 1.0 - az * az))
        elif ptype == "capsule":
            r, hh = float(size[0]), float(size[1])
            hz = hh * abs(float(R[2, 2])) + r
        else:
            hz = float(size[2] if len(size) >= 3 else 0.015)
        lowest = min(lowest, float(pos[2]) - hz)
    if not math.isfinite(lowest):
        return 0.015
    return max(0.0, -lowest) + 0.0004


def make_custom_parts(shape: str, w_m: float, d_m: float, h_m: float,
                      rgba: list[float], mass: float, mesh_file: str = "") -> list[dict]:
    if shape == "cylinder":
        return [{"type": "cylinder", "size": [w_m / 2, h_m / 2], "pos": [0, 0, h_m / 2],
                 "rgba": rgba, "mass": mass}]
    if shape == "sphere":
        r = min(w_m, d_m, h_m) / 2
        return [{"type": "sphere", "size": [r], "pos": [0, 0, r], "rgba": rgba, "mass": mass}]
    if shape == "tray":
        hx, hy = w_m / 2, d_m / 2
        floor_h = 0.006
        wall_h = max(0.010, h_m - floor_h)
        t = min(0.008, hx * 0.25, hy * 0.25)
        wz = floor_h + wall_h / 2
        return [
            {"type": "box", "size": [hx, hy, floor_h / 2], "pos": [0, 0, floor_h / 2], "rgba": rgba, "mass": mass * 0.4},
            {"type": "box", "size": [hx, t / 2, wall_h / 2], "pos": [0, hy - t / 2, wz], "rgba": rgba, "mass": mass * 0.15},
            {"type": "box", "size": [hx, t / 2, wall_h / 2], "pos": [0, -(hy - t / 2), wz], "rgba": rgba, "mass": mass * 0.15},
            {"type": "box", "size": [t / 2, max(0.002, hy - t), wall_h / 2], "pos": [hx - t / 2, 0, wz], "rgba": rgba, "mass": mass * 0.15},
            {"type": "box", "size": [t / 2, max(0.002, hy - t), wall_h / 2], "pos": [-(hx - t / 2), 0, wz], "rgba": rgba, "mass": mass * 0.15},
        ]
    if shape == "mesh" and mesh_file:
        return [{"type": "mesh", "mesh_file": mesh_file, "size": [w_m, d_m, h_m],
                 "pos": [0, 0, h_m / 2], "rgba": rgba, "mass": mass}]
    return [{"type": "box", "size": [w_m / 2, d_m / 2, h_m / 2], "pos": [0, 0, h_m / 2],
             "rgba": rgba, "mass": mass}]


def normalize_config(raw: list[dict]) -> list[dict]:
    catalog = {item["type"]: item for item in load_library()}
    seen = set()
    out = []
    for idx, item in enumerate(raw):
        obj = copy.deepcopy(item)
        base_id = "".join(c if (c.isalnum() or c == "_") else "_" for c in str(obj.get("id", f"obj_{idx}")))
        if not base_id or base_id[0].isdigit():
            base_id = f"obj_{base_id}"
        cid = base_id
        n = 2
        while cid in seen:
            cid = f"{base_id}_{n}"
            n += 1
        seen.add(cid)
        obj["id"] = cid

        if not obj.get("parts") and obj.get("type") in catalog:
            tpl = catalog[obj["type"]]
            obj["parts"] = copy.deepcopy(tpl["parts"])
            obj.setdefault("footprint", copy.deepcopy(tpl.get("footprint", [0.03, 0.03])))
            obj.setdefault("swatch", tpl.get("swatch", "#4a90b8"))
            obj.setdefault("role", tpl.get("role", ""))
        if not obj.get("parts"):
            obj["parts"] = [{"type": "box", "size": [0.015, 0.015, 0.015], "pos": [0, 0, 0.015],
                             "rgba": [0.6, 0.6, 0.65, 1.0], "mass": 0.02}]

        pos = obj.get("pos", [0.22, 0.0])
        obj["pos"] = [
            round(float(np.clip(pos[0], -0.02, 0.42)), 4),
            round(float(np.clip(pos[1], -0.34, 0.34)), 4),
        ]
        obj["yaw"] = round(float(obj.get("yaw", 0.0)), 2)
        obj["scale"] = round(float(np.clip(obj.get("scale", 1.0), 0.4, 2.5)), 3)
        obj["movable"] = bool(obj.get("movable", True))
        obj["jitter"] = round(float(np.clip(obj.get("jitter", 0.0), 0.0, 0.12)), 4)
        obj["label"] = str(obj.get("label", cid))
        obj["swatch"] = str(obj.get("swatch", "#4a90b8"))
        obj["footprint"] = [float(x) for x in obj.get("footprint", [0.03, 0.03])]
        obj["role"] = str(obj.get("role", ""))
        out.append(obj)
    return out


def add_to_spec(spec: mujoco.MjSpec, config: list[dict],
                mesh_export_map: dict | None = None, all_movable: bool = False):
    added_meshes = set()
    for obj in normalize_config(config):
        cid = obj["id"]
        scale = float(obj["scale"])
        yaw_rad = math.radians(float(obj["yaw"]))
        z0 = compute_base_z(obj)

        body = spec.worldbody.add_body(
            name=cid,
            pos=[obj["pos"][0], obj["pos"][1], z0],
            quat=[math.cos(yaw_rad / 2), 0.0, 0.0, math.sin(yaw_rad / 2)],
        )
        if obj["movable"] or all_movable:
            body.add_freejoint(name=f"{cid}_freejoint")

        for pi, part in enumerate(obj["parts"]):
            ptype = part.get("type", "box")
            g = body.add_geom()
            g.name = f"{cid}_g{pi}"
            g.type = GEOM_MAP.get(ptype, mujoco.mjtGeom.mjGEOM_BOX)
            g.group = 0

            pos = np.array(part.get("pos", [0.0, 0.0, 0.0]), dtype=float) * scale
            g.pos = pos.tolist()
            if "quat" in part:
                g.quat = [float(v) for v in part["quat"]]
            g.rgba = [float(v) for v in part.get("rgba", [0.8, 0.2, 0.2, 1.0])]

            if ptype == "mesh":
                mesh_file = Path(part["mesh_file"]).name
                src = CUSTOM_ASSETS_DIR / mesh_file
                mesh_name = f"custom_{Path(mesh_file).stem}"
                if mesh_name not in added_meshes and src.is_file():
                    m = spec.add_mesh(name=mesh_name)
                    if mesh_export_map is not None:
                        m.file = mesh_file
                        mesh_export_map[mesh_file] = src
                    else:
                        m.file = str(src.resolve())
                    m.scale = [scale, scale, scale]
                    added_meshes.add(mesh_name)
                g.meshname = mesh_name
            else:
                raw_size = [float(v) * scale for v in part.get("size", [0.015, 0.015, 0.015])]
                while len(raw_size) < 3:
                    raw_size.append(0.0)
                g.size = raw_size[:3]

            if part.get("visual_only"):
                g.contype = 0
                g.conaffinity = 0
                g.mass = 1e-5
            else:
                g.mass = max(1e-4, float(part.get("mass", 0.02)) * (scale ** 3))
                g.friction = [1.4, 0.012, 0.004]
                g.condim = 4
                g.solref = [0.005, 1.0]
                g.solimp = [0.95, 0.99, 0.001, 0.5, 2.0]


ROLLOUT_HELPER = '''"""Minimal helper for loading the exported SO-101 scene during ACT rollouts."""
from pathlib import Path
import mujoco
import numpy as np

JOINTS = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper"]
CAMERAS = ["front", "wrist"]
WIDTH, HEIGHT, FPS = 640, 480, 30
HOME = np.array([0.0, -90.0, 90.0, 70.0, 0.0, 25.0], dtype=np.float32)


def load_scene(xml_path: str | Path = "scene.xml"):
    model = mujoco.MjModel.from_xml_path(str(xml_path))
    data = mujoco.MjData(model)
    reset(model, data)
    return model, data


def to_ctrl(model: mujoco.MjModel, action_user) -> np.ndarray:
    a = np.asarray(action_user, dtype=float)
    lo, hi = model.actuator_ctrlrange.T
    out = np.deg2rad(a)
    out[5] = lo[5] + (a[5] / 100.0) * (hi[5] - lo[5])
    return np.clip(out, lo, hi)


def from_qpos(model: mujoco.MjModel, qpos) -> np.ndarray:
    lo, hi = model.actuator_ctrlrange.T
    q = np.array([qpos[model.joint(j).qposadr[0]] for j in JOINTS], dtype=float)
    out = np.rad2deg(q)
    out[5] = 100.0 * (q[5] - lo[5]) / (hi[5] - lo[5])
    return out.astype(np.float32)


def reset(model: mujoco.MjModel, data: mujoco.MjData):
    mujoco.mj_resetData(model, data)
    ctrl = to_ctrl(model, HOME)
    for j, v in zip(JOINTS, ctrl):
        data.qpos[model.joint(j).qposadr[0]] = v
    data.ctrl[:] = ctrl
    mujoco.mj_forward(model, data)
'''


def export_scene_zip(config: list[dict] | None = None) -> bytes:
    import scene

    cfg = normalize_config(load_config() if config is None else config)
    custom_mesh_map: dict[str, Path] = {}
    spec, robot_assets_dir = scene.build_spec(cfg, export_mode=True, mesh_export_map=custom_mesh_map)

    spec.compile()
    spec.meshdir = "assets"
    xml_str = spec.to_xml()

    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("scene.xml", xml_str)
        zf.writestr("scene_config.json", json.dumps(cfg, indent=2) + "\n")
        zf.writestr("rollout_helper.py", ROLLOUT_HELPER)
        if robot_assets_dir.is_dir():
            for stl in sorted(robot_assets_dir.glob("*.stl")):
                zf.write(stl, arcname=f"assets/{stl.name}")
        for name, src_path in custom_mesh_map.items():
            if src_path.is_file():
                zf.write(src_path, arcname=f"assets/{name}")
    return buf.getvalue()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--config", default=str(CONFIG_PATH))
    p.add_argument("--out", default="so101_scene.zip")
    args = p.parse_args()
    cfg = load_config(Path(args.config))
    raw = export_scene_zip(cfg)
    Path(args.out).write_bytes(raw)
    print(f"Exported {args.out} ({len(raw) // 1024} KB, {len(cfg)} objects)")


if __name__ == "__main__":
    main()
