"""Companion code of *Discrete Mechanics and Variational Integrators*.

Every mathematical object of the book is a protocol in `dmech.protocols`,
and every special case is a class that satisfies one of them. The code
needs 64-bit floats, which this module enables on import.
"""
import jax

jax.config.update("jax_enable_x64", True)

from .protocols import (  # noqa: E402
    DiscreteForce, DiscreteLagrangian, Force, Lagrangian, Quadrature)
from .tree import model  # noqa: E402
from .lagrangians import (  # noqa: E402
    DoublePendulum, HarmonicOscillator, Pendulum, acceleration, energy,
    mass_matrix, momentum, velocity)
from .quadrature import (  # noqa: E402
    Discretized, LeftRectangle, Midpoint, RightRectangle, Trapezoid)
from .forces import (  # noqa: E402
    JointDamping, JointTorque, MidpointForce, NoForce, SumOfForces)
from .integrator import (  # noqa: E402
    D1, D2, action, del_residual, discrete_momenta, rollout, step)
from .baselines import explicit_euler_step, rk4_step  # noqa: E402

__all__ = [
    "Lagrangian", "Quadrature", "DiscreteLagrangian", "Force",
    "DiscreteForce", "model",
    "HarmonicOscillator", "Pendulum", "DoublePendulum",
    "momentum", "velocity", "energy", "mass_matrix", "acceleration",
    "LeftRectangle", "RightRectangle", "Midpoint", "Trapezoid", "Discretized",
    "NoForce", "JointDamping", "JointTorque", "SumOfForces", "MidpointForce",
    "D1", "D2", "discrete_momenta", "step", "rollout", "action",
    "del_residual", "explicit_euler_step", "rk4_step",
]
