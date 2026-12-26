"""A top-down scripted grasp using the official Panda's dynamics and geometry."""

from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
import xml.etree.ElementTree as ET

import mujoco as mj
import numpy as np

ASSETS = Path(__file__).resolve().parents[1] / "assets" / "franka_emika_panda"
UPSTREAM = "0b8773ab17a2472e819ac366cd9f73d4df352435"
GRAVITY = 9.81


@dataclass(frozen=True)
class ObjectSpec:
    shape: str
    width: float
    depth: float
    height: float
    mass: float
    friction: float
    dx: float = 0.0
    dy: float = 0.0
    gravity_scale: float = 1.0
    contact_time: float = 0.012


@lru_cache(maxsize=1)
def make_model(spec):
    xml = ET.parse(ASSETS / "panda.xml").getroot()
    xml.find("compiler").set("meshdir", str(ASSETS / "assets"))
    xml.find("option").attrib.update(timestep="0.002", gravity=f"0 0 {-GRAVITY * spec.gravity_scale}",
                                    iterations="50", cone="elliptic", noslip_iterations="0")
    for section in ("tendon", "keyframe"):
        xml.remove(xml.find(section))
    arm = xml.find("worldbody")
    for body in arm.iter("body"):
        body.set("gravcomp", "1")
    hand = next(body for body in arm.iter("body") if body.get("name") == "hand")
    ET.SubElement(hand, "site", name="pinch_center", pos="0 0 0.103", size="0.001",
                  rgba="0 0 0 0")
    for finger in hand.findall("body"):
        for geom in finger.findall("geom"):
            if geom.get("class", "").startswith("fingertip_pad_collision"):
                geom.set("name", f'{finger.get("name")}_{geom.get("class")}')
            elif geom.get("class") == "collision":
                geom.attrib.update(contype="0", conaffinity="0")
    actuators = xml.find("actuator")
    actuators.remove(actuators.find("general[@name='actuator8']"))
    for index in (1, 2):
        ET.SubElement(actuators, "motor", name=f"jaw{index}", joint=f"finger_joint{index}",
                      ctrlrange="-40 12")
    ET.SubElement(arm, "light", pos="0.2 -1 2", dir="0.1 0.5 -1", diffuse="0.9 0.9 0.9")
    ET.SubElement(arm, "geom", name="floor", type="plane", size="2 2 0.05",
                  rgba="0.21 0.27 0.32 1", friction="0.9 0.005 0.0001")
    obj = ET.SubElement(arm, "body", name="payload",
                        pos=f"{0.50 + spec.dx} {spec.dy} {spec.height / 2 + 0.001}")
    ET.SubElement(obj, "freejoint", name="payload_free")
    sizes = {"box": (spec.depth / 2, spec.width / 2, spec.height / 2),
             "cylinder": (spec.width / 2, spec.height / 2),
             "ellipsoid": (spec.depth / 2, spec.width / 2, spec.height / 2)}
    ET.SubElement(obj, "geom", name="payload_geom", type=spec.shape,
                  size=" ".join(map(str, sizes[spec.shape])), mass=str(spec.mass),
                  rgba="0.94 0.34 0.12 1", friction=f"{spec.friction} 0.003 0.0001")
    contact = ET.SubElement(xml, "contact")
    for geom in hand.iter("geom"):
        name = geom.get("name")
        if name and "fingertip_pad_collision" in name:
            ET.SubElement(contact, "pair", geom1=name, geom2="payload_geom", condim="4",
                          friction=f"{spec.friction} {spec.friction} 0.003 0.0001 0.0001",
                          solref=f"{spec.contact_time} 1")
    return mj.MjModel.from_xml_string(ET.tostring(xml, encoding="unicode"))


def orientation_error(current, desired):
    current_quat = np.empty(4)
    desired_quat = np.empty(4)
    error = np.empty(3)
    mj.mju_mat2Quat(current_quat, current)
    mj.mju_mat2Quat(desired_quat, desired)
    mj.mju_subQuat(error, desired_quat, current_quat)
    return current.reshape(3, 3) @ error


def solve_ik(model, scratch, q, target, rotation, site):
    jac_pos = np.zeros((3, model.nv))
    jac_rot = np.zeros_like(jac_pos)
    lo, hi = model.jnt_range[:7].T
    q = q.copy()
    for _ in range(120):
        scratch.qpos[:7] = q
        mj.mj_fwdPosition(model, scratch)
        position_error = target - scratch.site_xpos[site]
        rotation_error = orientation_error(scratch.site_xmat[site], rotation)
        if np.linalg.norm(position_error) < 0.00015 and np.linalg.norm(rotation_error) < 0.001:
            return q
        mj.mj_jacSite(model, scratch, jac_pos, jac_rot, site)
        jac = np.vstack((jac_pos[:, :7], jac_rot[:, :7]))
        error = np.r_[position_error, rotation_error]
        delta = jac.T @ np.linalg.solve(jac @ jac.T + 0.0008 * np.eye(6), error)
        q = np.clip(q + np.clip(delta, -0.13, 0.13), lo + 0.002, hi - 0.002)
    raise RuntimeError(f"IK failed at {target}, position error={position_error}")


def run_trial(spec, force, capture=None):
    """Return lift/hold label and contact measurements in SI units."""
    if not 0 < force <= 40:
        raise ValueError("Expected closing command in (0, 40] N per finger.")
    model = make_model(spec)
    data = mj.MjData(model)
    scratch = mj.MjData(model)
    site = model.site("pinch_center").id
    obj = model.body("payload").id
    payload = model.geom("payload_geom").id
    floor = model.geom("floor").id
    finger_bodies = [model.body(name).id for name in ("left_finger", "right_finger")]
    home = np.array([0, 0, 0, -np.pi / 2, 0, np.pi / 2, -np.pi / 4])
    scratch.qpos[:7] = home
    mj.mj_fwdPosition(model, scratch)
    # Jaw closing axis is world Y, fingertips point straight down.
    rotation = np.diag([1., -1., -1.]).ravel()
    center = np.array([0.50, 0., spec.height / 2])
    hover = center + [0, 0, 0.12]
    lifted = center + [0, 0, 0.16]
    pre_q = solve_ik(model, scratch, home, hover, rotation, site)
    grip_q = solve_ik(model, scratch, pre_q, center, rotation, site)
    lift_q = solve_ik(model, scratch, grip_q, lifted, rotation, site)
    data.qpos[:7] = pre_q
    data.qpos[7:9] = 0.04
    mj.mj_forward(model, data)
    start_z = float(data.xpos[obj, 2])
    peak = 0.0
    hold_samples = []
    contact_force = np.zeros(6)
    max_tracking_error = 0.0
    phases = (("settle", 0.25, pre_q, pre_q), ("approach", 0.65, pre_q, grip_q),
              ("pinch", 0.45, grip_q, grip_q), ("lift", 0.75, grip_q, lift_q),
              ("hold", 0.55, lift_q, lift_q))
    for phase, duration, initial, target in phases:
        steps = round(duration / model.opt.timestep)
        for step in range(steps):
            t = (step + 1) / steps
            data.ctrl[:7] = initial + (t * t * (3 - 2 * t)) * (target - initial)
            data.ctrl[7:9] = 2.0 if phase in ("settle", "approach") else -force
            mj.mj_step(model, data)
            if capture is not None and step % 16 == 0:
                capture(model, data, phase)
            rise = float(data.xpos[obj, 2] - start_z)
            peak = max(peak, rise)
            if phase == "hold" and step % 5 == 0:
                normals = np.zeros(2)
                grounded = False
                for i in range(data.ncon):
                    contact = data.contact[i]
                    pair = (contact.geom1, contact.geom2)
                    if payload not in pair:
                        continue
                    other = pair[1] if pair[0] == payload else pair[0]
                    grounded |= other == floor
                    body = model.geom_bodyid[other]
                    if body in finger_bodies:
                        mj.mj_contactForce(model, data, i, contact_force)
                        normals[finger_bodies.index(body)] += contact_force[0]
                hold_samples.append((rise, float(normals[0]), float(normals[1]), grounded))
                max_tracking_error = max(max_tracking_error,
                                         float(np.linalg.norm(data.site_xpos[site] - lifted)))
    hold = np.asarray(hold_samples)
    bilateral = np.all(hold[:, 1:3] > 0.05, axis=1)
    success = np.all((hold[:, 0] >= 0.10) & bilateral & (hold[:, 3] == 0))
    if not np.isfinite(data.qpos).all() or any(w.number for w in data.warning):
        raise RuntimeError("MuJoCo reported a numerical or capacity warning.")
    return dict(success=int(success), peak_rise_m=peak, min_hold_rise_m=float(hold[:, 0].min()),
                final_rise_m=float(hold[-1, 0]), bilateral_hold_fraction=float(bilateral.mean()),
                left_normal_n=float(hold[:, 1].mean()), right_normal_n=float(hold[:, 2].mean()),
                floor_hold_fraction=float(hold[:, 3].mean()), tracking_error_m=max_tracking_error)

