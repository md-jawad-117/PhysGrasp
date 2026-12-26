"""An optional second attempt in the original MuJoCo world after a failed lift."""

import mujoco as mj
import numpy as np

from physgrasp.sim import run_trial, solve_ik


def attempt_recovery(spec, first_force, second_force):
    if second_force == first_force or not 0 < second_force <= 27:
        raise ValueError("Recovery requires a different force in (0, 27] N per finger.")
    state = None

    def capture(model, data, phase):
        nonlocal state
        if phase == "hold":
            state = model, data

    first = run_trial(spec, first_force, capture)
    if first["success"]:
        return dict(first_success=1, second_success=None, status="first_pass")
    model, data = state
    obj = model.body("payload").id
    site = model.site("pinch_center").id
    obj_geom = model.geom("payload_geom").id
    floor = model.geom("floor").id
    finger = {model.body(name).id: i for i, name in enumerate(("left_finger", "right_finger"))}
    dq = model.jnt_dofadr[model.joint("payload_free").id]

    data.ctrl[7:9] = 2.
    for _ in range(round(.75 / model.opt.timestep)):
        mj.mj_step(model, data)
    mj.mj_forward(model, data)
    center = data.xpos[obj].copy()
    info = dict(first_success=0, settled_xyz_m=center.tolist(),
                released_jaw_positions_m=data.qpos[7:9].tolist())
    if min(data.qpos[7:9]) < .035:
        return info | dict(second_success=0, status="jaw_open_failed")
    if (np.linalg.norm(center[:2] - [0.50, 0.]) > .065 or not .014 <= center[2] <= .085
            or np.linalg.norm(data.qvel[dq:dq+3]) > .04 or np.linalg.norm(data.qvel[dq+3:dq+6]) > 1.):
        return info | dict(second_success=0, status="outside_reacquisition_envelope")

    scratch = mj.MjData(model)
    rotation = np.diag([1., -1., -1.]).ravel()
    current = data.qpos[:7].copy()
    try:
        hover = solve_ik(model, scratch, current, center + [0, 0, .12], rotation, site)
        grip = solve_ik(model, scratch, hover, center, rotation, site)
        lift = solve_ik(model, scratch, grip, center + [0, 0, .16], rotation, site)
    except RuntimeError:
        return info | dict(second_success=0, status="ik_unreachable")

    def holds():
        if data.xpos[obj, 2] - center[2] < .10:
            return False
        totals = np.zeros(2)
        contact_force = np.zeros(6)
        for index in range(data.ncon):
            c = data.contact[index]
            if c.geom1 != obj_geom and c.geom2 != obj_geom:
                continue
            other = c.geom2 if c.geom1 == obj_geom else c.geom1
            if other == floor:
                return False
            side = finger.get(model.geom_bodyid[other])
            if side is not None:
                mj.mj_contactForce(model, data, index, contact_force)
                totals[side] += contact_force[0]
        return bool(np.all(totals > .05))

    success = True
    for start, target, duration, command, hold in (
            (current, hover, .55, 2., False), (hover, grip, .65, 2., False),
            (grip, grip, .45, -second_force, False), (grip, lift, .75, -second_force, False),
            (lift, lift, .55, -second_force, True)):
        steps = round(duration / model.opt.timestep)
        for step in range(steps):
            t = (step + 1) / steps
            data.ctrl[:7] = start + t*t*(3-2*t)*(target-start)
            data.ctrl[7:9] = command
            mj.mj_step(model, data)
            if hold and step % 5 == 0:
                success = holds() and success
    if not np.isfinite(data.qpos).all() or any(w.number for w in data.warning):
        raise RuntimeError("MuJoCo reported a warning during recovery.")
    return info | dict(second_success=int(success), status="regrasped" if success else "regrasp_failed",
                       final_rise_m=float(data.xpos[obj, 2] - center[2]))
