"""Preserve the failed grasp state and release a wedged pair of finger pads."""

from contextlib import contextmanager
from copy import copy

import mujoco as mj
import numpy as np

from physgrasp.sim import run_trial, solve_ik

OPEN_N = 2.
OPEN_MIN_M = .035
RELEASE_S = .75
JAM_CHECK_S = .12
FILTER_LIMIT_S = .24
FINGERS = ("left_finger", "right_finger")


def pads_by_side(model):
    return tuple({geom for geom in range(model.ngeom)
                  if model.geom_bodyid[geom] == model.body(name).id
                  and "fingertip_pad_collision" in model.geom(geom).name}
                 for name in FINGERS)


def cross_pad_contacts(data, sides):
    left, right = sides
    return sum((c.geom1 in left and c.geom2 in right) or (c.geom1 in right and c.geom2 in left)
               for c in data.contact)


@contextmanager
def separate_pads(model, sides):
    """Suppress only default pad-pad contacts while preserving all external pairs."""
    pads = np.asarray(sorted(set.union(*sides)), dtype=int)
    if not len(pads):
        raise ValueError("Expected named fingertip pad geoms.")
    mask = np.isin(np.arange(model.ngeom), pads)
    arrays = (model.geom_contype, model.geom_conaffinity, model.body_contype, model.body_conaffinity)
    typ, affinity, _, _ = before = tuple(a.copy() for a in arrays)
    common = int(typ[pads[0]])
    if common == 0 or not np.all(typ[pads] == common):
        raise ValueError("Release filter requires one active pad contact type.")
    flags = int(np.bitwise_or.reduce(typ | affinity))
    bit = next((1 << i for i in range(31) if not (flags & (1 << i))), None)
    if bit is None:
        raise ValueError("No spare MuJoCo contact bit.")
    try:
        model.geom_contype[pads] = bit
        model.geom_conaffinity[~mask & ((affinity & common) != 0)] |= bit
        for body in range(model.nbody):
            g = model.geom_bodyid == body
            model.body_contype[body] = np.bitwise_or.reduce(model.geom_contype[g], initial=0)
            model.body_conaffinity[body] = np.bitwise_or.reduce(model.geom_conaffinity[g], initial=0)
        yield
    finally:
        for live, saved in zip(arrays, before, strict=True):
            live[:] = saved


def release(model, data, fixed):
    data.ctrl[7:9] = OPEN_N
    sides = pads_by_side(model)
    dt = model.opt.timestep
    total = round(RELEASE_S / dt)
    check = round(JAM_CHECK_S / dt)
    for _ in range(check):
        mj.mj_step(model, data)
    contacts = cross_pad_contacts(data, sides)
    used = fixed and contacts > 0 and float(min(data.qpos[7:9])) < OPEN_MIN_M
    filtered = 0
    if used:
        with separate_pads(model, sides):
            for _ in range(round(FILTER_LIMIT_S / dt)):
                mj.mj_step(model, data)
                filtered += 1
                if min(data.qpos[7:9]) >= OPEN_MIN_M:
                    break
    for _ in range(total-check-filtered):
        mj.mj_step(model, data)
    mj.mj_forward(model, data)
    return dict(pad_contacts_at_check=int(contacts), filter_steps=filtered,
                released_jaw_positions_m=data.qpos[7:9].tolist())


def snapshot(spec, force):
    last = None

    def capture(model, data, phase):
        nonlocal last
        if phase == "hold" and last is None:
            last = (model, data)

    result = run_trial(spec, force, capture)
    if result["success"]:
        return result, None
    model, data = last
    flag = mj.mjtState.mjSTATE_INTEGRATION
    state = np.empty(mj.mj_stateSize(model, flag))
    mj.mj_getState(model, data, state, flag)
    return result, (model, state)


def clone_state(failed):
    initial, state = failed
    model = copy(initial)
    data = mj.MjData(model)
    mj.mj_setState(model, data, state, mj.mjtState.mjSTATE_INTEGRATION)
    mj.mj_forward(model, data)
    return model, data


def hold_sample(model, data, obj, geom, floor, fingers, start_z):
    if data.xpos[obj, 2] - start_z < .10:
        return False
    normals = np.zeros(2)
    contact_force = np.zeros(6)
    for index, c in enumerate(data.contact):
        if c.geom1 != geom and c.geom2 != geom:
            continue
        other = c.geom2 if c.geom1 == geom else c.geom1
        if other == floor:
            return False
        side = fingers.get(model.geom_bodyid[other])
        if side is not None:
            mj.mj_contactForce(model, data, index, contact_force)
            normals[side] += contact_force[0]
    return bool(np.all(normals > .05))


def retry(failed, force, fixed):
    if not 0 < force <= 27:
        raise ValueError("Expected a retry force in (0, 27] N per finger.")
    model, data = clone_state(failed)
    info = release(model, data, fixed)
    obj = model.body("payload").id
    geom = model.geom("payload_geom").id
    floor = model.geom("floor").id
    site = model.site("pinch_center").id
    fingers = {model.body(name).id: index for index, name in enumerate(FINGERS)}
    dq = model.jnt_dofadr[model.joint("payload_free").id]
    center = data.xpos[obj].copy()
    info["settled_xyz_m"] = center.tolist()
    if min(data.qpos[7:9]) < OPEN_MIN_M:
        return info | dict(success=0, status="jaw_open_failed")
    if (np.linalg.norm(center[:2] - [.5, 0.]) > .065 or not .014 <= center[2] <= .085
            or np.linalg.norm(data.qvel[dq:dq+3]) > .04 or np.linalg.norm(data.qvel[dq+3:dq+6]) > 1.):
        return info | dict(success=0, status="outside_reacquisition_envelope")

    scratch = mj.MjData(model)
    rotation = np.diag([1., -1., -1.]).ravel()
    q = data.qpos[:7].copy()
    try:
        hover = solve_ik(model, scratch, q, center + [0, 0, .12], rotation, site)
        grip = solve_ik(model, scratch, hover, center, rotation, site)
        lift = solve_ik(model, scratch, grip, center + [0, 0, .16], rotation, site)
    except RuntimeError:
        return info | dict(success=0, status="ik_unreachable")

    success = True
    phases = ((q, hover, .55, OPEN_N, False), (hover, grip, .65, OPEN_N, False),
              (grip, grip, .45, -force, False), (grip, lift, .75, -force, False),
              (lift, lift, .55, -force, True))
    for a, b, seconds, command, holding in phases:
        steps = round(seconds / model.opt.timestep)
        for index in range(steps):
            t = (index+1) / steps
            data.ctrl[:7] = a + t*t*(3-2*t)*(b-a)
            data.ctrl[7:9] = command
            mj.mj_step(model, data)
            if holding and index % 5 == 0:
                success = hold_sample(model, data, obj, geom, floor, fingers, center[2]) and success
    if not np.isfinite(data.qpos).all() or any(w.number for w in data.warning):
        raise RuntimeError("MuJoCo reported a numerical or capacity warning during retry.")
    return info | dict(success=int(success), status="regrasped" if success else "regrasp_failed",
                       final_rise_m=float(data.xpos[obj, 2]-center[2]))
