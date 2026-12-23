"""Classes that JAX treats as trees of arrays."""
import dataclasses

import jax


def static(default=dataclasses.MISSING):
    """A field that belongs to the type of an object, such as a dimension.

    JAX compiles a function once for each value of a static field, and never
    differentiates or batches over it.
    """
    return dataclasses.field(default=default, metadata={"static": True})


def model(cls):
    """Make `cls` a frozen dataclass whose fields are leaves of a JAX tree.

    A function of such an object can be compiled with `jax.jit`,
    differentiated with `jax.grad` and batched with `jax.vmap`, with the
    object as an ordinary argument. Fields declared with `static()` are not
    leaves.
    """
    cls = dataclasses.dataclass(frozen=True)(cls)
    fields = dataclasses.fields(cls)
    meta = [f.name for f in fields if f.metadata.get("static", False)]
    data = [f.name for f in fields if f.name not in meta]
    return jax.tree_util.register_dataclass(
        cls, data_fields=data, meta_fields=meta)
