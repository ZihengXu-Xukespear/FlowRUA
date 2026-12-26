"""Solve for a reference on an independent kinematic scratch state."""

import mujoco as mj
import numpy as np


def solve(m, d, site, start, goal, quat):
    low, high = m.actuator_ctrlrange[:6].T
    d.qpos[:6] = start
    q = np.empty(4)
    dr = np.empty(3)
    jp, jr = np.zeros((2, 3, m.nv))
    best = 1e9
    result = None
    for i in range(140):
        mj.mj_kinematics(m, d)
        mj.mj_comPos(m, d)
        mj.mj_camlight(m, d)
        mj.mj_fwdPosition(m, d)
        mj.mju_mat2Quat(q, d.site_xmat[site])
        mj.mju_subQuat(dr, np.array(quat), q)
        err = goal - d.site_xpos[site]
        delta = np.r_[err, 0.12 * (d.site_xmat[site].reshape(3, 3) @ dr)]
        cost = np.linalg.norm(delta)
        if cost < best:
            best = cost
            result = d.qpos[:6].copy()
        if cost < 0.00005:
            break
        mj.mj_jacSite(m, d, jp, jr, site)
        jac = np.vstack((jp[:, :6], 0.12 * jr[:, :6]))
        dq = np.linalg.solve(jac.T @ jac + 0.006**2 * np.eye(6), jac.T @ delta)
        d.qpos[:6] = np.clip(
            d.qpos[:6] + dq / max(1, np.abs(dq).max() / 0.2), low + 0.003, high - 0.003
        )
    return result, best
