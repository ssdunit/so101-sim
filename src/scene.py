"""SO-101 MuJoCo MjSpec scene builder with mesh-fitted gripper finger pads."""
from collections import OrderedDict
from functools import lru_cache
from pathlib import Path

import mujoco
import numpy as np

import sys
from pathlib import Path
_SRC_DIR = str(Path(__file__).resolve().parent)
if _SRC_DIR not in sys.path:
    sys.path.insert(0, _SRC_DIR)

import objects

JOINTS = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper"]
CAMERAS = ["front", "wrist"]
WIDTH, HEIGHT, FPS = 640, 480, 30

HOME_POSE = np.array([0.0, -90.0, 90.0, 70.0, 0.0, 25.0], dtype=float)

_MODEL_CONFIGS: OrderedDict[int, list[dict]] = OrderedDict()


SO101_ARCHIVE_URL = "https://github.com/TheRobotStudio/SO-ARM100/archive/refs/heads/main.zip"


def _download_so101(dest_root: Path) -> Path:
    """Download only Simulation/SO101/ from TheRobotStudio/SO-ARM100 into cache."""
    import io
    import urllib.request
    import zipfile

    print(f"SO-ARM100 meshes not found locally — downloading to {dest_root} ...")
    dest_root.mkdir(parents=True, exist_ok=True)
    with urllib.request.urlopen(SO101_ARCHIVE_URL, timeout=60) as resp:
        data = resp.read()

    prefix = "SO-ARM100-main/Simulation/SO101/"
    extracted = 0
    with zipfile.ZipFile(io.BytesIO(data)) as zf:
        for info in zf.infolist():
            if not info.filename.startswith(prefix) or info.is_dir():
                continue
            rel = info.filename[len(prefix):]
            out_path = dest_root / "Simulation" / "SO101" / rel
            out_path.parent.mkdir(parents=True, exist_ok=True)
            out_path.write_bytes(zf.read(info))
            extracted += 1

    xml_path = dest_root / "Simulation" / "SO101" / "so101_new_calib.xml"
    if not xml_path.is_file():
        raise FileNotFoundError(f"Downloaded SO-ARM100 ({extracted} files) but missing {xml_path}")
    print(f"Downloaded SO-ARM100 ({extracted} files) -> {xml_path}")
    return xml_path


def find_so101_xml() -> Path:
    candidates = [
        Path.cwd() / "SO-ARM100" / "Simulation" / "SO101" / "so101_new_calib.xml",
        objects.ROOT / "SO-ARM100" / "Simulation" / "SO101" / "so101_new_calib.xml",
        objects.ROOT / "SO101" / "so101_new_calib.xml",
        objects.get_cache_dir() / "SO-ARM100" / "Simulation" / "SO101" / "so101_new_calib.xml",
    ]
    for c in candidates:
        if c.is_file():
            return c
    return _download_so101(objects.get_cache_dir() / "SO-ARM100")


def _quat_to_mat(q) -> np.ndarray:
    w, x, y, z = q
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
    ], dtype=float)


@lru_cache(maxsize=2)
def _cached_base_model(xml_path_str: str) -> mujoco.MjModel:
    return mujoco.MjModel.from_xml_path(xml_path_str)


def _body_mesh_verts(base_model: mujoco.MjModel, body_name: str, prefer_substr: str = "") -> np.ndarray:
    """Return mesh vertices in body-local coordinates from the compiled base robot."""
    bid = base_model.body(body_name).id
    preferred, fallback = [], []
    for gid in range(base_model.ngeom):
        if base_model.geom_bodyid[gid] != bid:
            continue
        if base_model.geom_type[gid] != mujoco.mjtGeom.mjGEOM_MESH:
            continue
        mid = int(base_model.geom_dataid[gid])
        if mid < 0:
            continue
        mname = base_model.mesh(mid).name or ""
        vadr = int(base_model.mesh_vertadr[mid])
        vnum = int(base_model.mesh_vertnum[mid])
        verts = base_model.mesh_vert[vadr : vadr + vnum]
        R = _quat_to_mat(base_model.geom_quat[gid])
        p = base_model.geom_pos[gid]
        local_v = verts @ R.T + p
        fallback.append(local_v)
        if prefer_substr and prefer_substr in mname:
            preferred.append(local_v)
    chunks = preferred if preferred else fallback
    return np.vstack(chunks) if chunks else np.zeros((0, 3))


def _add_pad_box(body, name: str, lo: np.ndarray, hi: np.ndarray, inset: float = 0.0004):
    center = 0.5 * (lo + hi)
    half = 0.5 * (hi - lo)
    # Slightly inset wide dimensions so collision never extends outside the visual plastic
    half = np.where(half > 0.005, half - inset, half)
    half = np.maximum(half, 0.0022)
    body.add_geom(
        name=name,
        type=mujoco.mjtGeom.mjGEOM_BOX,
        size=half.tolist(),
        pos=center.tolist(),
        rgba=[0.14, 0.72, 0.42, 0.45],
        friction=[1.6, 0.015, 0.005],
        condim=4,
        solref=[0.005, 1.0],
        solimp=[0.95, 0.99, 0.001, 0.5, 2.0],
        group=3,
        contype=1,
        conaffinity=1,
        mass=1e-4,
    )


def _fit_jaw_collisions(spec: mujoco.MjSpec, base_model: mujoco.MjModel):
    """Disable bulging convex-hull jaw meshes and fit tight finger pads to the actual STLs."""
    for body in spec.bodies:
        if body.name == "gripper":
            for g in body.geoms:
                g.contype = 0
                g.conaffinity = 0

            body.add_camera(
                name="wrist",
                pos=[0.0, 0.048, -0.012],
                xyaxes=[1.0, 0.0, 0.0, 0.0, 0.94, -0.34],
                fovy=62.0,
            )

            verts = _body_mesh_verts(base_model, "gripper", "wrist_roll_follower")
            if len(verts):
                z_min = float(verts[:, 2].min())
                edges = [z_min, z_min + 0.018, z_min + 0.036, z_min + 0.054]
                for i in range(3):
                    mask = (verts[:, 2] >= edges[i]) & (verts[:, 2] <= edges[i + 1])
                    if np.count_nonzero(mask) >= 4:
                        s = verts[mask]
                        _add_pad_box(body, f"fixed_finger_pad_{i}", s.min(0), s.max(0))



        elif body.name == "moving_jaw_so101_v1":
            for g in body.geoms:
                g.contype = 0
                g.conaffinity = 0

            verts = _body_mesh_verts(base_model, "moving_jaw_so101_v1", "moving_jaw")
            if len(verts):
                span = verts.max(0) - verts.min(0)
                axis = int(np.argmax(span))
                if abs(float(verts[:, axis].min())) >= abs(float(verts[:, axis].max())):
                    tip_val, sign = float(verts[:, axis].min()), 1.0
                else:
                    tip_val, sign = float(verts[:, axis].max()), -1.0

                dist_from_tip = (verts[:, axis] - tip_val) * sign
                edges = [0.0, 0.018, 0.036, 0.054]
                for i in range(3):
                    mask = (dist_from_tip >= edges[i]) & (dist_from_tip <= edges[i + 1])
                    if np.count_nonzero(mask) >= 4:
                        s = verts[mask]
                        _add_pad_box(body, f"moving_finger_pad_{i}", s.min(0), s.max(0))


def build_spec(config=None, export_mode: bool = False, mesh_export_map: dict | None = None,
               all_movable: bool = False):
    """Construct the MjSpec for the SO-101 robot, tabletop, cameras, fitted pads, and objects."""
    robot_xml = find_so101_xml()
    robot_assets_dir = robot_xml.parent / "assets"
    base_model = _cached_base_model(str(robot_xml.resolve()))

    spec = mujoco.MjSpec.from_file(str(robot_xml))
    spec.option.timestep = 0.002
    spec.option.integrator = mujoco.mjtIntegrator.mjINT_IMPLICITFAST
    spec.option.cone = mujoco.mjtCone.mjCONE_ELLIPTIC
    spec.option.impratio = 10.0
    spec.option.iterations = 80
    spec.option.noslip_iterations = 10
    spec.visual.global_.offwidth = 1280
    spec.visual.global_.offheight = 960

    if not export_mode:
        spec.meshdir = str(robot_assets_dir.resolve())

    spec.worldbody.add_light(
        name="overhead", pos=[0.22, 0.0, 1.1], dir=[0.0, 0.0, -1.0],
        diffuse=[0.85, 0.85, 0.85], specular=[0.18, 0.18, 0.18], castshadow=True,
    )
    spec.worldbody.add_light(
        name="fill", pos=[0.6, -0.5, 0.7], dir=[-0.5, 0.4, -0.6],
        diffuse=[0.35, 0.35, 0.38], specular=[0.05, 0.05, 0.05], castshadow=False,
    )

    spec.worldbody.add_geom(
        name="table_top",
        type=mujoco.mjtGeom.mjGEOM_BOX,
        size=[0.36, 0.46, 0.02],
        pos=[0.18, 0.0, -0.02],
        rgba=[0.90, 0.89, 0.87, 1.0],
        friction=[1.0, 0.005, 0.001],
        condim=4,
        group=0,
    )
    spec.worldbody.add_geom(
        name="floor",
        type=mujoco.mjtGeom.mjGEOM_PLANE,
        size=[2.0, 2.0, 0.1],
        pos=[0.0, 0.0, -0.045],
        rgba=[0.18, 0.19, 0.21, 1.0],
        group=0,
    )

    spec.worldbody.add_camera(
        name="front",
        pos=[0.56, 0.0, 0.36],
        xyaxes=[0.0, 1.0, 0.0, -0.635, 0.0, 0.772],
        fovy=48.0,
    )

    _fit_jaw_collisions(spec, base_model)

    cfg = objects.normalize_config(objects.DEFAULT if config is None else config)
    objects.add_to_spec(spec, cfg, mesh_export_map=mesh_export_map, all_movable=all_movable)
    return spec, robot_assets_dir


def build_model(config=None, all_movable: bool = False) -> mujoco.MjModel:
    cfg = objects.normalize_config(objects.DEFAULT if config is None else config)
    spec, _ = build_spec(cfg, all_movable=all_movable)
    model = spec.compile()
    _MODEL_CONFIGS[id(model)] = cfg
    while len(_MODEL_CONFIGS) > 8:
        _MODEL_CONFIGS.popitem(last=False)
    return model


def joint_limits_user(model: mujoco.MjModel):
    lo_r, hi_r = model.actuator_ctrlrange.T
    lo = np.rad2deg(lo_r).astype(float)
    hi = np.rad2deg(hi_r).astype(float)
    lo[5], hi[5] = 0.0, 100.0
    return lo, hi


def to_ctrl(model: mujoco.MjModel, action_user) -> np.ndarray:
    a = np.asarray(action_user, dtype=float)
    lo, hi = model.actuator_ctrlrange.T
    q = np.deg2rad(a)
    q[5] = lo[5] + (a[5] / 100.0) * (hi[5] - lo[5])
    return np.clip(q, lo, hi)


def from_qpos(model: mujoco.MjModel, qpos) -> np.ndarray:
    lo, hi = model.actuator_ctrlrange.T
    q = np.array([qpos[model.joint(j).qposadr[0]] for j in JOINTS], dtype=float)
    out = np.rad2deg(q)
    out[5] = 100.0 * (q[5] - lo[5]) / (hi[5] - lo[5])
    return out.astype(np.float32)


def primary_object_name(model: mujoco.MjModel) -> str | None:
    cfg = _MODEL_CONFIGS.get(id(model), [])
    names = {model.body(i).name for i in range(model.nbody)}
    if "cube" in names:
        return "cube"
    for obj in cfg:
        if obj.get("movable") and obj["id"] in names:
            return obj["id"]
    for i in range(model.njnt):
        if model.jnt_type[i] == mujoco.mjtJoint.mjJNT_FREE:
            return model.body(model.jnt_bodyid[i]).name
    return None


def reset(model: mujoco.MjModel, data: mujoco.MjData, rng: np.random.Generator) -> np.ndarray:
    mujoco.mj_resetData(model, data)
    lo, hi = joint_limits_user(model)
    home = np.clip(HOME_POSE.copy(), lo, hi)
    ctrl = to_ctrl(model, home)
    for j, v in zip(JOINTS, ctrl):
        data.qpos[model.joint(j).qposadr[0]] = v
    data.ctrl[:] = ctrl

    cfg = _MODEL_CONFIGS.get(id(model), [])
    for obj in cfg:
        if not obj.get("movable"):
            continue
        jitter = float(obj.get("jitter", 0.0))
        if jitter <= 0.0:
            continue
        try:
            adr = model.joint(f"{obj['id']}_freejoint").qposadr[0]
        except KeyError:
            continue
        data.qpos[adr] += float(rng.uniform(-jitter, jitter))
        data.qpos[adr + 1] += float(rng.uniform(-jitter, jitter))

    mujoco.mj_forward(model, data)
    return home


def _z_extent(model, data, body_id: int) -> tuple[float, float]:
    """World-frame (lowest, highest) z of a body's collision geoms."""
    lo, hi = np.inf, -np.inf
    for g in range(model.ngeom):
        if model.geom_bodyid[g] != body_id or not model.geom_contype[g]:
            continue
        R = data.geom_xmat[g].reshape(3, 3)
        center, half = model.geom_aabb[g, :3], model.geom_aabb[g, 3:]
        z = float(data.geom_xpos[g][2] + R[2] @ center)
        dz = float(np.abs(R[2]) @ half)
        lo, hi = min(lo, z - dz), max(hi, z + dz)
    return lo, hi


def _touching_bodies(model, data, body_id: int) -> set[str]:
    names = set()
    for c in data.contact[: data.ncon]:
        b1, b2 = int(model.geom_bodyid[c.geom1]), int(model.geom_bodyid[c.geom2])
        if body_id in (b1, b2) and c.dist <= 0.001:
            names.add(model.body(b2 if b1 == body_id else b1).name)
    return names


def cube_in_box(model: mujoco.MjModel, data: mujoco.MjData) -> bool:
    """True when a released movable object rests inside any box/crate/tray container.

    The object must be over the box footprint, touching the box, reaching below
    its rim, and no longer touching the gripper. Reads data.contact, so call it
    after mj_step or mj_forward.
    """
    cfg = _MODEL_CONFIGS.get(id(model), [])
    boxes = [
        o for o in cfg
        if o["id"] == "box"
        or o.get("role") == "box"
        or o.get("type") in ("box_tray", "small_crate", "custom_tray")
    ]
    if not boxes:
        return False

    box_ids = {o["id"] for o in boxes}
    movables = [o["id"] for o in cfg if o.get("movable") and o["id"] not in box_ids]
    if not movables:
        target = primary_object_name(model)
        if target and target not in box_ids:
            movables = [target]

    for target in movables:
        try:
            tid = data.body(target).id
        except KeyError:
            continue
        touching = _touching_bodies(model, data, tid)
        if touching & {"gripper", "moving_jaw_so101_v1"}:
            continue
        bottom, _ = _z_extent(model, data, tid)
        for box_obj in boxes:
            name = box_obj["id"]
            if name not in touching:
                continue
            box = data.body(name)
            # centre of mass in the box's own frame, so rotated boxes work
            local = box.xmat.reshape(3, 3).T @ (data.body(target).xipos - box.xpos)
            fp = box_obj.get("footprint", [0.11, 0.11])
            sc = float(box_obj.get("scale", 1.0))
            hx = max(0.02, fp[0] * sc * 0.46)
            hy = max(0.02, fp[1] * sc * 0.46)
            _, rim = _z_extent(model, data, box.id)
            if abs(float(local[0])) < hx and abs(float(local[1])) < hy and bottom < rim - 0.004:
                return True
    return False
