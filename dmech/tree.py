"""Classes that JAX treats as trees of arrays."""
import dataclasses

import jax


def model(cls):
    """Make `cls` a frozen dataclass whose fields are leaves of a JAX tree.

    A function of such an object can be compiled with `jax.jit`,
    differentiated with `jax.grad` and batched with `jax.vmap`, with the
    object as an ordinary argument.
    """
    cls = dataclasses.dataclass(frozen=True)(cls)
    names = [field.name for field in dataclasses.fields(cls)]
    return jax.tree_util.register_dataclass(
        cls, data_fields=names, meta_fields=[])
