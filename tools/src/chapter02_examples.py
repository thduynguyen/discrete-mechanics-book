# %% [markdown]
# # Chapter 2 examples: momentum of a floating robot
#
# This notebook runs the numerical experiment of Sections 1.1 and 1.5 of
# [Chapter 2](https://thduynguyen.github.io/discrete-mechanics-book/chapter02):
# a robot that floats at rest while the springs in its joints swing its arm.
# It compares the drift of the center of mass in MuJoCo with that of a
# variational integrator, and asserts every number that Chapter 2 quotes for
# this robot.

# %%
import importlib.util
import subprocess
import sys

if importlib.util.find_spec("mujoco") is None:
    subprocess.run([sys.executable, "-m", "pip", "install", "--quiet",
                    "mujoco"], check=True)

import jax
import jax.numpy as jnp
import mujoco
import numpy as np

jax.config.update("jax_enable_x64", True)

# %% [markdown]
# ## 1. The robot
#
# A 10 kg base carries an arm of two 2 kg links. Both joints have a spring
# and start bent by 1 radian. There is no gravity, contact, damping or motor,
# so no external force acts and the center of mass must stay where it is.

# %%
MODEL = """
<mujoco>
  <option gravity="0 0 0"/>
  <worldbody>
    <body>
      <freejoint/>
      <geom type="box" size=".2 .2 .2" mass="10" contype="0" conaffinity="0"/>
      <body pos=".2 0 0">
        <joint type="hinge" axis="0 1 0" stiffness="10"/>
        <geom type="capsule" fromto="0 0 0 .5 0 0" size=".04" mass="2"
              contype="0" conaffinity="0"/>
        <body pos=".5 0 0">
          <joint type="hinge" axis="0 1 0" stiffness="10"/>
          <geom type="capsule" fromto="0 0 0 .5 0 0" size=".04" mass="2"
                contype="0" conaffinity="0"/>
        </body>
      </body>
    </body>
  </worldbody>
</mujoco>
"""
model = mujoco.MjModel.from_xml_string(MODEL)
duration = 10.0
bend = 1.0

# The defaults that Chapter 2 quotes.
assert model.opt.timestep == 0.002
assert model.opt.integrator == mujoco.mjtIntegrator.mjINT_EULER
print("MuJoCo", mujoco.__version__)

# %% [markdown]
# ## 2. Drift in MuJoCo
#
# The drift is the distance of the center of mass from its start after 10
# seconds.

# %%
def mujoco_drift(h, integrator):
    model.opt.timestep = h
    model.opt.integrator = integrator
    data = mujoco.MjData(model)
    data.qpos[7:] = bend
    mujoco.mj_forward(model, data)
    start = data.subtree_com[1].copy()
    for _ in range(round(duration / h)):
        mujoco.mj_step(model, data)
    mujoco.mj_forward(model, data)
    return np.linalg.norm(data.subtree_com[1] - start)


EULER = mujoco.mjtIntegrator.mjINT_EULER
RK4 = mujoco.mjtIntegrator.mjINT_RK4
drift = {(name, h): mujoco_drift(h, integrator)
         for name, integrator in (("Euler", EULER), ("RK4", RK4))
         for h in (0.01, 0.002)}
for (name, h), value in drift.items():
    print(f"{name:6s} h = {h:5.3f} s: drift {1000 * value:.4f} mm")

assert np.isclose(drift["Euler", 0.01], 0.074, atol=0.001)
assert np.isclose(drift["Euler", 0.002], 0.015, atol=0.001)
assert np.isclose(drift["RK4", 0.01], 0.00024, atol=0.00001)

# %% [markdown]
# ## 3. Drift of a variational integrator
#
# The coordinates are the position and angle of the base and the two joint
# angles, so the joint forces never appear. The discrete Lagrangian replaces
# each velocity of a link by the change of its position or angle over the
# step, divided by $h$, and evaluates the springs at the start of the step.
# The masses and inertias are those of the MuJoCo model.

# %%
def pitch_inertia(body):
    rotation = np.zeros(9)
    mujoco.mju_quat2Mat(rotation, model.body_iquat[body])
    rotation = rotation.reshape(3, 3)
    return (rotation @ np.diag(model.body_inertia[body]) @ rotation.T)[1, 1]


mass = jnp.array(model.body_mass[1:])
inertia = jnp.array([pitch_inertia(body) for body in (1, 2, 3)])
stiffness = 10.0


def link_poses(q):
    """Centers of mass and angles of the three links."""
    def axis(angle):
        return jnp.array([jnp.cos(angle), -jnp.sin(angle)])

    angles = jnp.array([q[2], q[2] + q[3], q[2] + q[3] + q[4]])
    shoulder = q[:2] + 0.2 * axis(angles[0])
    elbow = shoulder + 0.5 * axis(angles[1])
    centers = jnp.stack([q[:2], shoulder + 0.25 * axis(angles[1]),
                         elbow + 0.25 * axis(angles[2])])
    return centers, angles


def discrete_lagrangian(q0, q1, h):
    centers0, angles0 = link_poses(q0)
    centers1, angles1 = link_poses(q1)
    kinetic = 0.5 / h**2 * (mass @ jnp.sum((centers1 - centers0)**2, axis=1)
                            + inertia @ (angles1 - angles0)**2)
    potential = 0.5 * stiffness * jnp.sum(q0[3:]**2)
    return h * (kinetic - potential)


D1 = jax.grad(discrete_lagrangian, 0)
D2 = jax.grad(discrete_lagrangian, 1)
D2D1 = jax.jacobian(D1, 1)


def variational_drift(h):
    def step(carry, _):
        q, p, guess = carry
        q_next = q + guess
        for _ in range(6):                      # Newton's method
            q_next = q_next - jnp.linalg.solve(D2D1(q, q_next, h),
                                               p + D1(q, q_next, h))
        return (q_next, D2(q, q_next, h), q_next - q), q_next

    def center(q):
        return mass @ link_poses(q)[0] / mass.sum()

    q0 = jnp.array([0.0, 0.0, 0.0, bend, bend])
    start = (q0, jnp.zeros(5), jnp.zeros(5))
    _, path = jax.lax.scan(step, start, None, length=round(duration / h))
    distance = jnp.linalg.norm(jax.vmap(center)(path) - center(q0), axis=1)
    return float(distance.max()), float(jnp.ptp(path[:, 3]))


variational, swing = variational_drift(0.01)
print(f"variational integrator, h = 0.010 s: largest drift {variational:.1e} m"
      f" while the shoulder swings through {swing:.2f} rad")
assert variational < 1e-9
assert swing > 1.0
