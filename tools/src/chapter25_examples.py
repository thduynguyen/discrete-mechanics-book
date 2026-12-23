# %% [markdown]
# # Chapter 25 examples: turning a cube in the hand
#
# This notebook runs the controller of
# [Chapter 25](https://thduynguyen.github.io/discrete-mechanics-book/chapter25).
# It turns a cube about the vertical and tips it over an edge, repeats both
# tasks with simplified and with wrong models, and measures the creep of a
# grasp with explicit contact forces. The times depend on the machine, so the
# notebook asserts only their ratios.

# %%
import os

os.environ["XLA_FLAGS"] = "--xla_force_host_platform_device_count=8"

import time
from functools import partial

import jax
import jax.numpy as jnp
import numpy as np

import dmech as dm

# %% [markdown]
# ## 1. The hand, the tasks and the simulated hand (Section 1)

# %%
half, radius = 0.03 * jnp.ones(3), 0.01
fingers = tuple(range(1, 5))
home = jnp.array([[-0.045, 0.0, 0.03], [0.045, 0.0, 0.03],
                  [0.0, -0.045, 0.03], [0.0, 0.045, 0.03]])
center = jnp.array([0.0, 0.0, 0.03])
rest = dm.State(jnp.array([[1.0, 0.0, 0.0, 0.0]] * 5),
                jnp.concatenate([center[None], home]),
                jnp.zeros((5, 3)), jnp.zeros((5, 3)))
soft = dm.CompliantContact(d=1e3, dt=1e5)
Q = dm.UnitQuaternion()
quarter = np.pi / 2
tasks = {"turn": Q.exp(jnp.array([0.0, 0.0, quarter])),
         "tip": Q.exp(jnp.array([quarter, 0.0, 0.0]))}


def hand(mass=0.2):
    """The cube and four fingertips, which their servos hold in space."""
    inertia = jnp.concatenate([jnp.diagonal(dm.box_inertia(
        mass, 2 * half))[None], 1e3 * jnp.ones((4, 3))])
    return dm.DrivenBodies(
        m=jnp.array([mass] + [0.05] * 4), inertia=inertia,
        k=jnp.array([0.0] + [300.0] * 4), d=jnp.array([0.0] + [4.0] * 4),
        g=jnp.array([9.81] + [0.0] * 4))


def scene(mu=0.5):
    return dm.Together((dm.BoxOnFloor(half, mu, 0),
                        dm.SpheresOnBox(half, radius, mu, 0, fingers)))


def full(targets):
    """Targets for all five bodies. The servo of the cube has k = 0."""
    return jnp.concatenate([jnp.zeros((*targets.shape[:-2], 1, 3)), targets],
                           axis=-2)


interval, fine = 0.04, 0.002


@jax.jit
def simulated_hand(state, targets):
    """The hand that the controller moves: small steps, accurate solver."""
    def advance(s, target):
        s, lam, error = dm.batch_step(hand(), scene(), soft, dm.newton, s,
                                      target, fine)
        return s, (s, lam, error)

    return jax.lax.scan(advance, state, full(targets))


def angle(state, goal):
    return jnp.linalg.norm(Q.log(Q.compose(Q.inverse(goal), state.quat[0])))


# %% [markdown]
# ## 2. The planner (Section 2)
#
# A plan holds the targets of the four fingertips at a few instants. The
# matrix `interpolation` maps them to the targets of all steps.

# %%
shares = jax.sharding.NamedSharding(
    jax.sharding.Mesh(np.array(jax.devices()), ("plans",)),
    jax.sharding.PartitionSpec("plans"))
low, high = jnp.array([-0.07, -0.07, 0.012]), jnp.array([0.07, 0.07, 0.07])


def interpolation(times, instants):
    return jnp.array(np.stack([np.interp(times, instants, row)
                               for row in np.eye(len(instants))], axis=1))


def controller(h=0.01, sweeps=20, law=soft, mu=0.5, mass=0.2, samples=256,
               horizon=0.32, knots=5, tau=0.02,
               sigma=lambda remaining: 0.012):
    """The update of the plan, its shift and the instants of the plan."""
    steps = int(round(horizon / h))
    instants = np.linspace(0.0, horizon, knots)
    every_step = interpolation(h * (np.arange(steps) + 1), instants)
    bodies, contacts = hand(mass), dm.Closest(scene(mu), 8)
    solver = partial(dm.matrix_gauss_seidel, iterations=sweeps)

    def penalty(state, goal):
        turn = Q.log(Q.compose(Q.inverse(goal), state.quat[0]))
        offset = state.x[0] - center
        far = jnp.linalg.norm(state.x[1:] - state.x[0], axis=1) - 0.05
        return (turn @ turn + 400.0 * offset @ offset
                + 200.0 * jnp.sum(jnp.maximum(far, 0.0) ** 2))

    def cost(plan, state, goal):
        def advance(carry, target):
            s, total = carry
            s, _, _ = dm.batch_step(bodies, contacts, law, solver, s, target,
                                    h)
            return (s, total + h * penalty(s, goal)), None

        targets = full(jnp.einsum("tk,kfi->tfi", every_step, plan))
        (s, total), _ = jax.lax.scan(advance, (state, 0.0), targets)
        return total / horizon + penalty(s, goal)

    @jax.jit
    def improve(plan, state, goal, key):
        noise = sigma(angle(state, goal)) * jax.random.normal(
            key, (samples, *plan.shape))
        plans = jnp.clip(plan + noise.at[0].set(0.0), low, high)
        plans = jax.lax.with_sharding_constraint(plans, shares)
        costs = jax.vmap(cost, in_axes=(0, None, None))(plans, state, goal)
        costs = jnp.where(jnp.isfinite(costs), costs, jnp.inf)
        return jnp.einsum("n,nkfi->kfi", jax.nn.softmax(-costs / tau), plans)

    later = np.minimum(instants + interval, horizon)
    return improve, interpolation(later, instants), instants


def run(planner, goal, seed, seconds=2.0):
    """One run of the hand. Returns states, impulses and errors."""
    improve, shift, instants = planner
    count = int(round(interval / fine))
    send = interpolation(fine * (np.arange(count) + 1), instants)
    state, plan = rest, jnp.stack([home] * len(instants))
    key, path = jax.random.key(seed), []
    for _ in range(int(round(seconds / interval))):
        key, now = jax.random.split(key)
        plan = improve(plan, state, goal, now)
        state, history = simulated_hand(
            state, jnp.einsum("tk,kfi->tfi", send, plan))
        path.append(history)
        plan = jnp.einsum("ab,bfi->afi", shift, plan)
    return jax.tree.map(lambda *leaves: np.concatenate(leaves), *path)


def update_time(planner, repeat=40):
    """The median time of one update in milliseconds."""
    improve, _, instants = planner
    plan, clock = jnp.stack([home] * len(instants)), []
    for seed in range(repeat + 1):
        start = time.perf_counter()
        jax.block_until_ready(improve(plan, rest, tasks["turn"],
                                      jax.random.key(seed)))
        clock.append(time.perf_counter() - start)
    return 1e3 * float(np.median(clock[1:]))


def study(planner, seeds=5):
    """Both tasks with several sequences of random numbers."""
    result = {}
    for name, goal in tasks.items():
        reached, final, offset, paths = [], [], [], []
        for seed in range(seeds):
            s, lam, error = run(planner, goal, seed)
            remaining = np.array(jax.vmap(lambda q: angle(
                dm.State(q, None, None, None), goal))(s.quat))
            below = np.nonzero(remaining < 0.2)[0]
            reached.append(fine * (below[0] + 1) if len(below) else np.inf)
            final.append(remaining[-1])
            offset.append(1e3 * np.linalg.norm(s.x[-1, 0] - center))
            paths.append((s, lam, remaining))
        final = np.array(final)
        result[name] = dict(
            reached=np.array(reached), final=final, offset=np.array(offset),
            solved=int((final < 0.2).sum()), time=float(np.median(reached)),
            late=np.concatenate([p[2][len(p[2]) // 2:] for p in paths]),
            paths=paths)
    return result


def report(label, result):
    for name, r in result.items():
        print(f"{label:16s} {name:4s}: {r['solved']} of {len(r['final'])} "
              f"solved, below 0.2 rad after {np.round(r['reached'], 2)} s "
              f"(median {r['time']:.2f}), final angle "
              f"{np.round(r['final'], 3)}, offset {np.round(r['offset'], 1)} "
              f"mm, angle in the second half: median "
              f"{np.median(r['late']):.3f}, largest {r['late'].max():.3f}",
              flush=True)


# %% [markdown]
# ## 3. The two tasks (Section 3)

# %%
reference = study(controller())
report("reference", reference)
updates = {"reference": update_time(controller())}
print(f"one update takes {updates['reference']:.0f} ms")

# %% [markdown]
# What the fingers do while the cube tips: the mean normal force of each
# finger, the force of the palm, and the height of the centre, from the moment
# the cube begins to tip until 0.3 rad remain.

# %%
for seed, (s, lam, remaining) in enumerate(reference["tip"]["paths"]):
    last = np.nonzero(remaining < 0.3)[0][0]
    first = np.nonzero(remaining[:last] > 1.45)[0][-1] + 1
    normal = lam[first:last, 8:, 0].mean(axis=0) / fine
    palm = lam[first:last, :8, 0].sum(axis=1) / fine
    rise = 1e3 * (s.x[:last, 0, 2].max() - 0.03)
    low_front = 1e3 * s.x[first:last, 3, 2].mean()
    high_back = 1e3 * s.x[first:last, 4, 2].mean()
    print(f"seed {seed}: tips from {fine * first:.2f} to {fine * last:.2f} s,"
          f" normal force front {normal[2]:.1f} N at {low_front:.0f} mm, back "
          f"{normal[3]:.1f} N at {high_back:.0f} mm, sides {normal[0]:.1f} and "
          f"{normal[1]:.1f} N, palm {palm.mean():.1f} N, nothing on the palm "
          f"{100 * (palm < 1e-6).mean():.0f} % of the time, centre rises by "
          f"{rise:.0f} mm")
    assert palm.mean() < 0.8 * 0.2 * 9.81 and rise > 15.0
    assert low_front < 30.0 < high_back
for name in tasks:
    r = reference[name]
    assert r["solved"] == 5 and r["reached"].max() < 0.6
    assert r["final"].max() < 0.1 and r["offset"].max() < 10.0

# %% [markdown]
# ## 4. The model of the planner (Section 4)

# %%
variants = {
    "5 sweeps": dict(sweeps=5), "exact Coulomb": dict(law=dm.RigidContact()),
    "step 20 ms": dict(h=0.02), "step 40 ms": dict(h=0.04),
    "friction 0.3": dict(mu=0.3), "friction 0.8": dict(mu=0.8),
    "mass 0.4 kg": dict(mass=0.4)}
results = {"reference": reference}


def compare(options):
    for label, o in options.items():
        planner = controller(**o)
        results[label] = study(planner)
        updates[label] = update_time(planner)
        report(label, results[label])
        print(f"{label}: one update takes {updates[label]:.0f} ms")


compare(variants)
for label, result in results.items():
    solved = result["turn"]["solved"] + result["tip"]["solved"]
    print(f"{label}: {solved} of 10 runs solved")
    assert solved <= 6 if label == "step 40 ms" else solved == 10

# %% [markdown]
# ## 5. Explicit contact forces (Section 5)
#
# Four fingers hold the cube in the air with constant targets. The explicit
# step computes the contact impulses from the velocity of the last step and
# adds them to the momentum. No contact problem is solved.

# %%
lift = jnp.array([0.0, 0.0, 0.06])
squeeze = home * jnp.array([0.04 / 0.045, 0.04 / 0.045, 1.0]) + lift
held = dm.State(rest.quat, jnp.concatenate([(center + lift)[None], squeeze]),
                rest.spin, rest.push)
target = full(home * jnp.array([0.03 / 0.045, 0.03 / 0.045, 1.0]) + lift)
target = target.at[1, 1].add(1e-4)               # breaks the symmetry
only_fingers = dm.SpheresOnBox(half, radius, 0.5, 0, fingers)


def poses(s):
    return jax.vmap(dm.rotation)(s.quat), s.x


def explicit_grasp(law, h, seconds):
    def advance(carry, _):
        s, v = carry
        contacts = only_fingers(poses(s))
        G, b = law.terms(contacts, h)
        lam = law.cone.project(-(contacts.J @ v + b) / G, contacts.mu)
        kick = jnp.einsum("mia,mi->a", contacts.J, lam).reshape(5, 6)
        s = dm.State(s.quat, s.x, s.spin + kick[:, :3], s.push + kick[:, 3:])
        omega, nu = dm.step_velocity(hand(), s, target, h, 3)
        s, _, _ = dm.batch_step(hand(), only_fingers, law,
                                lambda problem: jnp.zeros((4, 3)), s, target,
                                h)
        return (s, jnp.concatenate([omega, nu], axis=1).reshape(-1)), (s, lam)

    return jax.jit(lambda: jax.lax.scan(
        advance, (held, jnp.zeros(30)), None,
        length=int(round(seconds / h)))[1])()


contacts = only_fingers(poses(held))
rows = contacts.J.reshape(12, 30)
W = rows @ dm.body_response(hand(), jnp.zeros((5, 3)), 1e-3) @ rows.T
weight = 0.2 * 9.81
values, vectors = np.linalg.eigh(np.array(W))
largest = values[-1]
print(f"W_n = {W[0, 0]:.1f}, W_t = {W[1, 1]:.1f}, largest eigenvalue "
      f"{largest:.1f} per kg")
print(f"h = 1 ms: d_t up to {2 / (1e-3 * largest):.1f} N s/m, creep of at "
      f"least {1e3 * 0.5e-3 * largest * weight / 4:.1f} mm/s; d_t = 1e5 N s/m "
      f"needs h = {2e6 / (1e5 * largest):.2f} microseconds")
# The eigenvector pushes every finger around the vertical axis of the cube.
push = np.array(contacts.J[:, :, 3:6]).transpose(0, 2, 1) @ (
    vectors[:, -1].reshape(4, 3, 1))                # in world axes
arm = np.array(squeeze - (center + lift))
around = np.cross(arm, push[..., 0])
assert np.allclose(around[:, :2], 0.0, atol=1e-9)
assert np.ptp(around[:, 2]) < 1e-9 and abs(around[0, 2]) > 1e-3
assert np.isclose(largest, 50.0, rtol=0.02)
assert np.isclose(2 / (1e-3 * largest), 40.0, rtol=0.02)
assert np.isclose(1e3 * 0.5e-3 * largest * weight / 4, 12.0, atol=0.5)


def growth(law, h):
    """The largest eigenvalue of W / Gamma, at most 2 in a stable step."""
    G = jnp.tile(law.terms(contacts, h)[0], 4)
    return float(jnp.linalg.eigvalsh(W / jnp.sqrt(G[:, None] * G)).max())


creep = {}
for damping in (20.0, 40.0, 50.0):
    law = dm.CompliantContact(k=1e4, d=20.0, dt=damping)
    s, lam = explicit_grasp(law, 1e-3, 1.0)
    below = 1e3 * np.array(s.x[:, 1, 2] - s.x[:, 0, 2])
    force = np.array(lam[-200:, :, 1:]) / 1e-3
    jump = float(np.abs(np.diff(force, axis=0)).max())
    creep[damping] = (below[-1] - below[-501]) / 0.5, jump
    print(f"d_t = {damping:.0f} N s/m, largest eigenvalue "
          f"{growth(law, 1e-3):.2f}: the cube sinks at "
          f"{creep[damping][0]:.1f} mm/s relative to the fingers, f_t / d_t = "
          f"{1e3 * weight / 4 / damping:.1f} mm/s, friction jumps by up to "
          f"{jump:.1e} N from step to step")
s, lam, error = jax.jit(lambda: dm.batch_rollout(
    hand(), only_fingers, soft, partial(dm.matrix_gauss_seidel,
                                        iterations=100), held,
    jnp.broadcast_to(target, (1000, 5, 3)), 0.01))()
below = 1e3 * np.array(s.x[:, 1, 2] - s.x[:, 0, 2])
print(f"implicit, d_t = 1e5 N s/m, h = 10 ms: the cube sinks by "
      f"{below[-1] - below[0]:.4f} mm in 10 s, 10 f_t / d_t = "
      f"{1e4 * weight / 4 / 1e5:.4f} mm")
for damping in (20.0, 40.0):
    assert np.isclose(creep[damping][0], 1e3 * weight / 4 / damping,
                      rtol=0.02) and creep[damping][1] < 1e-3
assert growth(dm.CompliantContact(k=1e4, d=20.0, dt=40.0), 1e-3) < 2.0
assert growth(dm.CompliantContact(k=1e4, d=20.0, dt=50.0), 1e-3) > 2.0
assert creep[50.0][1] > 1.0 and below[-1] - below[0] < 0.1

# %% [markdown]
# The planners of Section 4 that passed solve every task in less than twice the
# time of the reference. Larger steps save time.

# %%
for label in ("5 sweeps", "exact Coulomb", "step 20 ms", "friction 0.3",
              "friction 0.8", "mass 0.4 kg"):
    for name in tasks:
        assert results[label][name]["time"] < 2.0 * reference[name]["time"]
assert updates["step 20 ms"] < 0.8 * updates["reference"]

# %% [markdown]
# ## 6. Failure modes (Section 6)
#
# The size of the random changes, their number, and a longer horizon.

# %%
compare({
    "noise 6 mm": dict(sigma=lambda remaining: 0.006),
    "noise 24 mm": dict(sigma=lambda remaining: 0.024),
    "shrinking noise": dict(sigma=lambda remaining: 0.003 + 0.009 *
                            jnp.minimum(1.0, remaining / 0.5)),
    "64 samples": dict(samples=64), "1024 samples": dict(samples=1024),
    "horizon 0.48 s": dict(horizon=0.48, knots=7)})
late = {label: np.median(np.concatenate([r["late"] for r in result.values()]))
        for label, result in results.items()}
print({label: round(float(value), 3) for label, value in late.items()})
both = {label: result["turn"]["time"] + result["tip"]["time"]
        for label, result in results.items()}
assert both["noise 6 mm"] > 1.5 * both["reference"]
assert both["64 samples"] > 1.1 * both["reference"]
assert both["horizon 0.48 s"] > 1.1 * both["reference"]
assert updates["1024 samples"] > 2.5 * updates["reference"]
assert late["shrinking noise"] > 0.8 * late["reference"]

# %% [markdown]
# The data of the figure: poses of one run of each task and the angles of all
# runs.

# %%
import pathlib

if pathlib.Path("tools/src").is_dir():
    data = {}
    for name, seed in (("turn", 0), ("tip", 1)):
        s, lam, _ = reference[name]["paths"][seed]
        data |= {f"x_{name}": s.x, f"quat_{name}": s.quat[:, 0],
                 f"push_{name}": lam[:, 8:, 0] / fine,
                 f"angle_{name}": np.stack(
                     [p[2] for p in reference[name]["paths"]])}
    np.savez_compressed("tools/src/fig_chapter25.npz", **data)
