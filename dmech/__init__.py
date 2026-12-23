"""Companion code of *Discrete Mechanics and Variational Integrators*.

Every mathematical object of the book is a protocol in `dmech.protocols`,
and every special case is a class that satisfies one of them. The code
needs 64-bit floats, which this module enables on import.
"""
import jax

jax.config.update("jax_enable_x64", True)

from .protocols import (  # noqa: E402
    Constraint, DiscreteForce, DiscreteLagrangian, Force, Joint, Lagrangian,
    LieGroup, Quadrature, Retraction)
from .tree import model, static  # noqa: E402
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
from .groups import (  # noqa: E402
    SE3, SO3, Cayley, Euclidean, Exponential, PairRetraction, Power,
    PowerRetraction, Product, body_group, hat, vee)
from .lie import (  # noqa: E402
    EndpointForce, GroupDiscretized, ad, between, euler_poincare, group_D1,
    group_D2, group_grad, group_rollout, group_step, tangent, world_momentum)
from .rigid import (  # noqa: E402
    FreeRotation, HeavyTop, MoserVeselov, RigidBody, box_inertia,
    cayley_momentum, cayley_velocity, inverse3)
from .constraints import (  # noqa: E402
    BallJoint, Free, Hinge, Rod, Slider, Weld, constrained_rollout,
    constrained_step, constraint_jacobian, normals, project_momentum,
    step_error)
from .mechanism import (  # noqa: E402
    WORLD, Bodies, FloatingBase, HingeTree, Joints, JointTorques, Reduced,
    Restricted, joint_jacobians, kinematic_jacobian, pose_of, rod_chain,
    tree_solve, tree_step, world_pose)
from .protocols import (  # noqa: E402
    Cone, ContactGeometry, ContactLaw, ContactSolver, VelocityConstraint)
from .contact import (  # noqa: E402
    BouncingContact, CompliantContact, ContactProblem, Contacts, FrictionCone,
    Frictionless, FrictionPyramid, RigidContact)
from .solvers import (  # noqa: E402
    admm, gauss_seidel, impulse_of, interior_point, newton)
from .geometry import (  # noqa: E402
    BoxOnFloor, SpheresOnBox, Together, Unconstrained, contact_frame,
    contact_jacobian, contact_problem, contact_rollout, contact_step)
from .batch import (  # noqa: E402
    Closest, DrivenBodies, QuaternionCayley, State, UnitQuaternion,
    batch_rollout, batch_step, body_response, matrix_gauss_seidel, rotation,
    step_velocity)
from .higher import (  # noqa: E402
    FIVE_STEPS, TRIPLE_JUMP, Galerkin, composed, galerkin_step, gauss,
    lobatto)
from .rolling import rolling_step  # noqa: E402
from .impact import first_zero, impact_step, impulse  # noqa: E402

__all__ = [
    "Constraint", "DiscreteForce", "DiscreteLagrangian", "Force", "Joint",
    "Lagrangian", "LieGroup", "Quadrature", "Retraction", "model", "static",
    "DoublePendulum", "HarmonicOscillator", "Pendulum", "acceleration",
    "energy", "mass_matrix", "momentum", "velocity", "Discretized",
    "LeftRectangle", "Midpoint", "RightRectangle", "Trapezoid", "JointDamping",
    "JointTorque", "MidpointForce", "NoForce", "SumOfForces", "D1", "D2",
    "action", "del_residual", "discrete_momenta", "rollout", "step",
    "explicit_euler_step", "rk4_step", "SE3", "SO3", "Cayley", "Euclidean",
    "Exponential", "PairRetraction", "Power", "PowerRetraction", "Product",
    "body_group", "hat", "vee", "EndpointForce", "GroupDiscretized", "ad",
    "between", "euler_poincare", "group_D1", "group_D2", "group_grad",
    "group_rollout", "group_step", "tangent", "world_momentum", "FreeRotation",
    "HeavyTop", "MoserVeselov", "RigidBody", "box_inertia", "cayley_momentum",
    "cayley_velocity", "inverse3", "BallJoint", "Free", "Hinge", "Rod",
    "Slider", "Weld", "constrained_rollout", "constrained_step",
    "constraint_jacobian", "normals", "project_momentum", "step_error",
    "WORLD", "Bodies", "FloatingBase", "HingeTree", "Joints", "JointTorques",
    "Reduced", "Restricted", "joint_jacobians", "kinematic_jacobian",
    "pose_of", "rod_chain", "tree_solve", "tree_step", "world_pose", "Cone",
    "ContactGeometry", "ContactLaw", "ContactSolver", "VelocityConstraint",
    "BouncingContact", "CompliantContact", "ContactProblem", "Contacts",
    "FrictionCone", "Frictionless", "FrictionPyramid", "RigidContact", "admm",
    "gauss_seidel", "impulse_of", "interior_point", "newton", "BoxOnFloor",
    "SpheresOnBox", "Together", "Unconstrained", "contact_frame",
    "contact_jacobian", "contact_problem", "contact_rollout", "contact_step",
    "Closest", "DrivenBodies", "QuaternionCayley", "State", "UnitQuaternion",
    "batch_rollout", "batch_step", "body_response", "matrix_gauss_seidel",
    "rotation", "step_velocity", "FIVE_STEPS", "TRIPLE_JUMP", "Galerkin",
    "composed", "galerkin_step", "gauss", "lobatto", "rolling_step",
    "first_zero", "impact_step", "impulse",
]
