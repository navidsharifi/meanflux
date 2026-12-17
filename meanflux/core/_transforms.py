"""Introspection of the active `torch.func` transforms.

PyTorch has no public query for whether code runs inside a `torch.func`
transform. A solver needs one, because under `vmap` its convergence flags
have no single value to read on the host, and it captures CUDA graphs
only outside transforms. This module is the one place
MeanFlux reads PyTorch's private interpreter stack, the design Optora ended
up with, so a change in PyTorch is a fix here only.
"""

from torch._C import _functorch
from torch._C._functorch import TransformType

__all__ = ["transform_active", "vmap_active"]


def _active_transforms() -> list[TransformType]:
    """Return the kinds of the active `torch.func` transforms, outermost first."""
    get_interpreter_stack = getattr(_functorch, "get_interpreter_stack", None)
    if get_interpreter_stack is None:
        return _walk_interpreter_stack()
    stack = get_interpreter_stack()
    return [] if stack is None else [interpreter.key() for interpreter in stack]


def _walk_interpreter_stack() -> list[TransformType]:
    """Read the interpreter stack where PyTorch exposes only its top.

    Older releases of PyTorch, down to the supported minimum, lack
    `get_interpreter_stack`. The stack is then read one level at a time, by
    popping each layer after looking at it, which is how PyTorch's own
    `temporarily_pop_interpreter_stack` works, and every layer is pushed
    back in order, so the caller's transforms are left as they were.

    Returns:
        The kinds of the active transforms, outermost first.
    """
    kinds: list[TransformType] = []
    layers = []
    try:
        while (interpreter := _peek_interpreter_stack()) is not None:
            kinds.append(interpreter.key())
            layers.append(_functorch.pop_dynamic_layer_stack())
    finally:
        for layer in reversed(layers):
            _functorch.push_dynamic_layer_stack(layer)
    return kinds[::-1]


def _peek_interpreter_stack() -> _functorch.CInterpreter | None:
    """Return the innermost interpreter, or `None` when no transform is active.

    The type stubs of PyTorch leave out the `None`, which this signature
    restores.
    """
    return _functorch.peek_interpreter_stack()


def vmap_active() -> bool:
    """Return whether the caller runs inside a `torch.func.vmap`, at any level."""
    return TransformType.Vmap in _active_transforms()


def transform_active() -> bool:
    """Return whether the caller runs inside any `torch.func` transform."""
    return bool(_active_transforms())
