"""Build Keras models whose variables have a shape but no memory.

The model's own code runs, on tensors without data. That is what Keras does to infer
shapes, but it gives up easily, and then computes for real: on a model with hundreds of
GB of weights, for hours. On torch, this module closes the gaps:

* a call on real tensors inside a constructor is traced instead of computed;
* small constants keep their values (:func:`_small_values_mode`), since code may ask a tensor
  for the size of an image or for where to split;
* a layer that cannot be traced is asked for the output shape it declares.

JAX and TensorFlow trace in a way that hides every value, so there such a call is
computed, with weights that are zeros for as long as it needs them.

Of layers that are alike only the first is traced, on every backend: see ``repeat``.
"""

import contextlib
import functools
import importlib
import warnings

import keras
import numpy as np
from keras.src.backend.common import global_state, variables
from keras.src.backend.common.stateless_scope import get_stateless_scope
from keras.src.backend.common.symbolic_scope import in_symbolic_scope

from zeromodels.conversion.zeroload.repeat import repeated_layers

_PENDING = "uninitialized_variables"
_NAMES = "object_name_uids"
SMALL = 4096  # items


def torch_backend(name):
    """The module ``name`` of Keras's torch backend, such as ``"core"``.

    Keras 3.16 moved these modules into a package called ``ops``.
    """
    backend = importlib.import_module("keras.src.backend.torch")
    return getattr(getattr(backend, "ops", backend), name)


@contextlib.contextmanager
def skeleton():
    """Models built inside the block have variables without memory.

    Shapes, dtypes and paths are all there. The values are not, so the model cannot run
    before ``keras_weights.load_weights``.
    """
    pending = global_state.get_global_attribute(_PENDING)
    created = []
    global_state.set_global_attribute(_PENDING, created)
    # Automatic names ("dense_3") count up for the whole process. Start afresh, so that
    # building the same model twice gives the same variable paths.
    names = global_state.get_global_attribute(_NAMES)
    global_state.set_global_attribute(_NAMES, None)
    try:
        with (
            keras.StatelessScope(initialize_variables=False) as scope,
            repeated_layers(),
            _traced() if keras.backend.backend() == "torch" else _zero_weights(),
        ):
            yield
        for variable in created:
            # A layer may assign to its own variable while it is built.
            value = scope.get_current_value(variable)
            if value is not None:
                variable._initializer = _constant(value)
    finally:
        # Keras would allocate everything on this list at the end of the next scope.
        global_state.set_global_attribute(_PENDING, pending or [])
        global_state.set_global_attribute(_NAMES, names)


def _constant(value):
    return lambda shape, dtype=None: keras.ops.cast(value, dtype)


@contextlib.contextmanager
def _zero_weights():
    """Let weights without memory be zeros when a layer uses them.

    Keras would draw random numbers for each use of a weight.
    """
    original = variables.Variable.value

    def value(self):
        if self._value is None and self.trainable:
            scope = get_stateless_scope()
            if scope is None or scope.get_current_value(self) is None:
                zeros = keras.ops.zeros(self._shape, dtype=self._dtype)
                return self._maybe_autocast(zeros)
        return original.fget(self)

    variables.Variable.value = property(value)
    try:
        yield
    finally:
        variables.Variable.value = original


@contextlib.contextmanager
def _traced():
    with _symbolic_ops(), _symbolic_calls(), _small_values_mode()():
        yield


@contextlib.contextmanager
def _symbolic_ops():
    """Let ``ops.repeat`` and ``ops.full`` infer shapes without computing.

    Up to at least Keras 3.16.0 they fail on the meta device. Keras then silently runs
    the whole layer for real, which for a large model takes hours.
    """
    import torch

    core, backend_numpy = torch_backend("core"), torch_backend("numpy")
    originals = {name: getattr(backend_numpy, name) for name in ("repeat", "full")}

    def repeat(x, repeats, axis=None):
        if core.get_device() != "meta" or not isinstance(repeats, int):
            return originals["repeat"](x, repeats, axis=axis)
        return core.convert_to_tensor(x).repeat_interleave(repeats, dim=axis)

    def full(shape, fill_value, dtype=None):
        if core.get_device() != "meta" or np.ndim(fill_value):
            return originals["full"](shape, fill_value, dtype=dtype)
        dtype = core.to_torch_dtype(dtype or keras.config.floatx())
        out = torch.empty(shape, dtype=dtype, device="meta")
        return out.fill_(fill_value) if out.numel() <= SMALL else out

    backend_numpy.repeat, backend_numpy.full = repeat, full
    try:
        yield
    finally:
        for name, original in originals.items():
            setattr(backend_numpy, name, original)


@contextlib.contextmanager
def _symbolic_calls():
    """Turn calls on real tensors into calls that only work out shapes.

    Some constructors finish with a dummy forward pass, to be sure that every layer is
    built. Without weights Keras would generate random ones for it, at full size.

    The layers still run their own ``call``, on tensors without data. Passing them a
    ``KerasTensor`` instead would skip it in layers that define ``compute_output_spec``,
    and leave whatever they build in ``call`` unbuilt. Only when ``call`` cannot do
    without values is that function used, for that layer alone.
    """
    original = keras.layers.Layer.__call__
    inferred = keras.layers.Layer.compute_output_spec

    def call(self, *args, **kwargs):
        if in_symbolic_scope():
            try:
                return original(self, *args, **kwargs)
            except Exception:
                declares = type(self).compute_output_spec is not inferred
                if not declares or not _on_meta_device():
                    raise
                return _declared_output(self, args, kwargs)
        leaves = keras.tree.flatten((args, kwargs))
        if any(map(_is_symbolic, leaves)) or not any(map(_is_real, leaves)):
            return original(self, *args, **kwargs)  # Keras traces it itself
        real = args, kwargs
        args, kwargs = keras.tree.map_structure(_spec, (args, kwargs))
        mixed = any(map(_is_symbolic, keras.tree.flatten((args, kwargs))))

        def run(*args, **kwargs):
            if mixed:  # Keras refuses numpy arrays next to tensors
                args, kwargs = keras.tree.map_structure(_no_numpy, (args, kwargs))
            try:
                return original(self, *args, **kwargs)
            except Exception as error:
                if _on_meta_device():
                    warnings.warn(
                        f"Keras cannot work out the shapes of {self.name} without "
                        "computing, which may take long. The reason: "
                        f"{_root_cause(error)}",
                        stacklevel=2,
                    )
                raise

        output = keras.src.backend.compute_output_spec(run, *args, **kwargs)
        if self.variables:
            return output
        # Nothing large is involved, and the result may be a constant of the model,
        # such as the attention mask of Swin.
        args, kwargs = real
        return original(self, *args, **kwargs)

    keras.layers.Layer.__call__ = call
    try:
        yield
    finally:
        keras.layers.Layer.__call__ = original


def build_all(model):
    """Build the layers of a functional ``model`` that are not built yet, for example
    after some were exchanged. Call it inside :func:`skeleton`."""

    def example(tensor):
        shape = [n or 1 for n in tensor.shape]
        return keras.ops.zeros(shape, tensor.dtype)

    model(keras.tree.map_structure(example, model._inputs_struct))


def unbuilt(model):
    """Names of the layers that may lack weights, because they are not built."""
    return [
        layer.name
        for layer in model._flatten_layers()
        if not layer.built
        and type(layer).build is not keras.layers.Layer.build
        and not any(True for _ in layer._flatten_layers(False))
    ]


def check_built(model):
    """Warn about layers without weights: nothing would be loaded into them."""
    missing = unbuilt(model)
    if missing:
        names = ", ".join(missing[:5]) + (", ..." if len(missing) > 5 else "")
        warnings.warn(
            f"{len(missing)} layers of {model.name} were not built, so they get no "
            f"weights: {names}. Do not use this model unless you know that its real "
            "counterpart does not build them either.",
            stacklevel=3,
        )


def _declared_output(layer, args, kwargs):
    """What ``layer`` says it returns, as torch tensors without data."""
    import torch

    to_torch_dtype = torch_backend("core").to_torch_dtype

    def spec(value):
        if not isinstance(value, torch.Tensor):
            return value
        dtype = keras.backend.standardize_dtype(value.dtype)
        return keras.KerasTensor(tuple(value.shape), dtype)

    def tensor(value):
        if not isinstance(value, keras.KerasTensor):
            return value
        shape = [1 if n is None else n for n in value.shape]
        return torch.empty(shape, dtype=to_torch_dtype(value.dtype), device="meta")

    args, kwargs = keras.tree.map_structure(spec, (args, kwargs))
    return keras.tree.map_structure(tensor, layer.compute_output_spec(*args, **kwargs))


def _on_meta_device():
    """Whether torch is working without data. If that fails, Keras computes."""
    return torch_backend("core").get_device() == "meta"


def _root_cause(error):
    while error.__cause__ is not None:
        error = error.__cause__
    frame = error.__traceback__
    while frame.tb_next is not None:
        frame = frame.tb_next
    code = frame.tb_frame.f_code
    message = str(error).strip().partition("\n")[0]
    return f"{type(error).__name__}: {message} ({code.co_filename}:{frame.tb_lineno})"


def _is_symbolic(value):
    return isinstance(value, keras.KerasTensor)


def _is_real(value):
    return isinstance(value, np.ndarray) or (
        keras.ops.is_tensor(value) and not _is_symbolic(value)
    )


def _no_numpy(value):
    if isinstance(value, np.ndarray):
        return keras.ops.convert_to_tensor(value)
    return value


def _spec(value):
    """The shape and dtype of a real tensor. Small integer ones stay as they are: a
    layer may need their values, such as the grid of an image, to know its shapes."""
    if not _is_real(value):
        return value
    dtype = keras.backend.standardize_dtype(value.dtype)
    if "int" in dtype and np.prod(value.shape) <= SMALL:
        return value
    return keras.KerasTensor(tuple(value.shape), dtype)


@functools.cache
def _small_values_mode():
    import torch
    from torch.overrides import TorchFunctionMode

    reads = {"item", "tolist", "numpy", "cpu", "__array__", "__iter__", "__contains__"}
    reads |= {"__int__", "__index__", "__float__", "__bool__", "__len__"}
    changes = {"__setitem__", "copy_", "fill_", "zero_", "add_", "sub_", "mul_", "div_"}
    # What these return has no meaning before something is written to all of it.
    unknown = ("empty", "rand", "normal", "uniform", "multinomial", "bernoulli")
    overwrites = {"fill_", "zero_"}

    def flat(value):
        if isinstance(value, (list, tuple)):
            for part in value:
                yield from flat(part)
        elif isinstance(value, dict):
            yield from flat(list(value.values()))
        elif isinstance(value, torch.Tensor):
            yield value

    def nested(replace, value):
        if type(value) in (list, tuple):
            return type(value)(nested(replace, part) for part in value)
        if isinstance(value, dict):
            return {key: nested(replace, part) for key, part in value.items()}
        return replace(value)

    def is_number(value):
        return hasattr(value, "_known") and value.numel() == 1

    def number(value):
        return value._known.item() if is_number(value) else value

    def with_data(value):
        if isinstance(value, torch.Tensor) and value.is_meta:
            return value._known
        if isinstance(value, str) and value == "meta":
            return "cpu"
        if isinstance(value, torch.device) and value.type == "meta":
            return torch.device("cpu")
        return value

    def real(value):
        """``value`` with every tensor and device replaced by the one with data."""
        return nested(with_data, value)

    class SmallValues(TorchFunctionMode):
        """Remembers the values of small tensors on the meta device.

        A tensor made from constants, or computed from such tensors, gets its real
        values in ``_known``. Asking a tensor for its values then works.
        """

        def __torch_function__(self, func, types, args=(), kwargs=None):
            kwargs = kwargs or {}
            name = getattr(func, "__name__", "")
            tensors = [t for t in flat((args, kwargs)) if t.is_meta]
            known = all(hasattr(t, "_known") for t in tensors)
            if tensors and known and name in reads:
                return func(*real(args), **real(kwargs))
            if name == "empty_like" and str(kwargs.get("device")) == "meta":
                # How Keras takes the data away from a tensor (convert_to_tensor).
                # Keras 3.16 also passes a dtype, which may be None.
                out = func(*args, **kwargs)
                if known and out.numel() <= SMALL:
                    out._known = real(args[0]).to(out.dtype)
                return out
            if tensors and name in overwrites:
                out = func(*args, **kwargs)
                target = torch.zeros(out.shape, dtype=out.dtype, device="cpu")
                if out.numel() <= SMALL and all(
                    hasattr(t, "_known") for t in tensors[1:]
                ):
                    out._known = func(target, *real(args[1:]), **real(kwargs))
                return out
            if tensors and name in changes and not known:
                vars(tensors[0]).pop("_known", None)
            try:
                out = func(*args, **kwargs)
            except Exception:
                if tensors and known:
                    return func(*real(args), **real(kwargs))
                if any(map(is_number, tensors)):
                    # A size that was computed with tensors, such as a padding.
                    return func(*nested(number, args), **nested(number, kwargs))
                raise
            if not known or any(word in name for word in unknown):
                return out
            outs = out if isinstance(out, (tuple, list)) else (out,)
            if tensors and name in changes:
                with contextlib.suppress(Exception):
                    func(*real(args), **real(kwargs))
            elif all(
                isinstance(t, torch.Tensor) and t.is_meta and t.numel() <= SMALL
                for t in outs
            ):
                with contextlib.suppress(Exception):
                    values = func(*real(args), **real(kwargs))
                    values = values if isinstance(out, (tuple, list)) else (values,)
                    for t, value in zip(outs, values):
                        t._known = value
            return out

    return SmallValues
