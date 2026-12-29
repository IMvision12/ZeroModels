"""Build layers that are alike without tracing each of them.

To build a model Keras runs every layer on tensors without data: once or more to create
what is inside it, and once to learn what comes out. A language model has dozens of
blocks that differ in nothing but their name, and for a small model on TensorFlow this
takes several times as long as reading the weights.

Inside :func:`repeated_layers` only the first of such layers is traced. The others get
the same ``build`` calls, in the same order, and the same output. Two layers are alike
when their class and all their attributes are, at any depth, and they are called on
inputs of the same shape and dtype. A layer that is not entirely the same afterwards, for
example because it sets something up when it runs, is traced after all.
"""

import contextlib
import functools
import re
from dataclasses import dataclass
from typing import Any

import keras
import numpy as np
from keras.src.backend.common.stateless_scope import get_stateless_scope

SMALL = 1 << 16  # bytes; larger arrays are alike only if they are the same object

# Of what Keras itself keeps on a layer, only this has an influence on `build` or `call`.
_SETTINGS = {
    "_allow_non_tensor_positional_args",
    "_convert_input_args",
    "_dtype_policy",
    "_input_spec",
    "_remat_mode",
    "_supports_masking",
    "_trainable",
    "activity_regularizer",
    "autocast",
}
_PLAIN = (type(None), bool, int, float, complex, str, bytes, np.generic, np.dtype)
_HAS_CONFIG = (
    keras.constraints.Constraint,
    keras.dtype_policies.DTypePolicy,
    keras.initializers.Initializer,
    keras.regularizers.Regularizer,
)


@dataclass
class _Traced:
    layer: Any
    state: tuple  # the description of the layer after its call
    output: Any  # what `compute_output_spec` returned, or None if that is not known


@contextlib.contextmanager
def repeated_layers():
    """Trace only the first of the layers that are alike, inside the block."""
    layer_class = keras.layers.Layer
    call, infer = layer_class.__call__, layer_class.compute_output_spec
    traced = {}  # description of a layer and its inputs -> _Traced
    known, seen = {}, {}  # id(layer) -> output or outputs, while the layer is called

    def repeated_call(self, *args, **kwargs):
        key = _key(self, args, kwargs)
        if key is None:
            return call(self, *args, **kwargs)
        first = traced.get(key)
        if first is not None and _build_like(first, self):
            known[id(self)] = first.output
            try:
                return call(self, *args, **kwargs)
            finally:
                del known[id(self)]
        seen[id(self)] = []
        try:
            result = call(self, *args, **kwargs)
        finally:
            outputs = seen.pop(id(self))
        if first is None:
            # A layer that asks more than once may do so for different inputs.
            output = outputs[0] if len(outputs) == 1 else None
            traced[key] = _Traced(self, _describe(self), output)
        return result

    def repeated_infer(self, *args, **kwargs):
        output = known.get(id(self))
        if output is None:
            output = infer(self, *args, **kwargs)
            if id(self) in seen:
                seen[id(self)].append(output if _is_dense(output) else None)
            return output
        return keras.tree.map_structure(_fresh, output)

    layer_class.__call__ = repeated_call
    layer_class.compute_output_spec = repeated_infer
    try:
        yield
    finally:
        layer_class.__call__ = call
        layer_class.compute_output_spec = infer


def _build_like(first, layer):
    """Build ``layer`` like ``first.layer`` was. Returns whether they are alike now."""
    was_built = layer.built
    _repeat_build(first.layer, layer, set())
    if _describe(layer) == first.state:
        return True
    if not was_built and type(layer).build is keras.layers.Layer.build:
        # Let Keras build it by running it. What is built already stays as it is.
        layer.built = False
        layer._tracker.unlock()
    return False


def _repeat_build(first, layer, seen):
    shapes = first._build_shapes_dict
    if layer.built or not first.built or shapes is None or id(layer) in seen:
        return
    seen.add(id(layer))
    # With a `build` of its own, a layer creates its weights and often its sublayers
    # there. Without one, Keras builds the sublayers first, by running the layer.
    has_build = type(layer).build is not keras.layers.Layer.build
    if has_build:
        layer.build(**shapes)
    with layer._open_name_scope():
        for a, b in zip(first._layers, layer._layers):
            _repeat_build(a, b, seen)
    if not has_build and all(sublayer.built for sublayer in layer._layers):
        layer.build(**shapes)


def _key(layer, args, kwargs):
    """What decides how ``layer`` is built, or ``None`` if Keras should just call it."""
    leaves = keras.tree.flatten((args, kwargs))
    if (
        not _needs_tracing(layer)
        or not any(isinstance(leaf, keras.KerasTensor) for leaf in leaves)
        or not _is_dense(leaves)
        or any(getattr(leaf, "_keras_mask", None) is not None for leaf in leaves)
    ):
        return None
    key = _describe(layer), _describe(args), _describe(kwargs)
    try:
        hash(key)
    except TypeError:
        return None
    return key


def _needs_tracing(layer):
    """Whether Keras runs ``layer`` to build it, or to learn what comes out. Most layers
    of Keras itself have methods that tell, which is faster than any comparison."""
    if isinstance(layer, keras.Model):
        return False
    cls, base = type(layer), keras.layers.Layer
    tells_output = (
        cls.compute_output_spec is not base.compute_output_spec
        or cls.compute_output_shape is not base.compute_output_shape
    )
    return not tells_output or bool(layer._layers and cls.build is base.build)


class _Itself:
    """Stands for an object of which nothing is known: it is only like itself."""

    def __init__(self, value):
        self.value = value

    def __eq__(self, other):
        return isinstance(other, _Itself) and self.value is other.value

    def __hash__(self):
        return id(self.value)


def _describe(value, outer=()):
    """A tuple that is equal for values that make no difference to a layer. ``outer``
    are the layers that ``value`` is in."""
    if isinstance(value, _PLAIN):
        return type(value), value
    if isinstance(value, keras.layers.Layer):
        return _describe_layer(value, outer)
    if isinstance(value, keras.KerasTensor):
        return "tensor", tuple(value.shape), value.dtype
    if isinstance(value, keras.Variable):
        scope = get_stateless_scope()
        assigned = scope is not None and scope.get_current_value(value) is not None
        path = _relative(value.path, outer)
        return "variable", path, value.shape, value.dtype, value.trainable, assigned
    if isinstance(value, np.ndarray) and value.nbytes <= SMALL and value.dtype != "O":
        return "array", value.shape, value.dtype, value.tobytes()
    if isinstance(value, (list, tuple)):
        return "list", *(_describe(item, outer) for item in value)
    if isinstance(value, dict):
        return "dict", *((_describe(k), _describe(v, outer)) for k, v in value.items())
    if isinstance(value, (set, frozenset)):
        return "set", frozenset(_describe(item, outer) for item in value)
    if isinstance(value, keras.random.SeedGenerator):
        return ("seeds",)  # each layer has its own
    if isinstance(value, keras.layers.InputSpec):
        return "spec", repr(value)
    if isinstance(value, _HAS_CONFIG):
        with contextlib.suppress(Exception):
            return type(value), repr(value.get_config())
    return _Itself(value)


def _describe_layer(layer, outer):
    if layer in outer:
        return "outer", outer.index(layer)
    inside = (*outer, layer)
    skipped = _internals()
    # A torch module keeps its sublayers apart from its other attributes.
    attributes = vars(layer) | vars(layer).get("_modules", {})
    return (
        type(layer),
        _unnumbered(layer.name),
        layer.built,
        layer.path and _relative(layer.path, outer),
        *(
            (name, _describe(value, inside))
            for name, value in sorted(attributes.items())
            if name not in skipped and not name.startswith("_self_")
        ),
    )


@functools.cache
def _internals():
    """Attributes that every layer has, and that say nothing about its type."""
    known = vars(keras.layers.Layer(name="any")).keys()
    return known - _SETTINGS | {"_auto_config", "_torch_params"}


def _relative(path, outer):
    """``path`` as seen from the layer around it, which may have another number."""
    around = outer[-1].path if outer else None
    return _unnumbered(path.removeprefix(f"{around}/") if around else path)


def _unnumbered(name):
    # Keras calls the first one "dense" and the next "dense_1".
    return re.sub(r"\d+", "#", re.sub(r"_\d+(?=/|$)", "", name))


def _is_dense(value):
    return not any(
        getattr(leaf, "sparse", False) or getattr(leaf, "ragged", False)
        for leaf in keras.tree.flatten(value)
    )


def _fresh(value):
    """A new tensor like ``value``: Keras notes on a tensor which layer made it."""
    if isinstance(value, keras.KerasTensor):
        return keras.KerasTensor(value.shape, value.dtype)
    return value
