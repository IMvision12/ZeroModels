"""Generate on torch without repeating the checks of Keras for every token.

JAX and TensorFlow compile the decode loop, so what Keras does around a layer and an
operation is done once. On torch it is done again for every layer and every token, which
takes several times as long as calling torch itself.

Inside :func:`quick_calls` there are two short cuts. Neither changes a result:

* A layer is called the normal way once. After that only its ``call`` runs, with inputs
  cast to its dtype, if the normal way does nothing else for this layer and these
  inputs. That is not so with a mask, a hook, ``training=True`` or mixed precision, for
  example. Then the layer is called the normal way every time.
* Three small functions that Keras calls hundreds of times per token answer the common
  case themselves and leave the others to the original.

This is only for the thread that is in the block. Other threads get what they always get.
"""

import contextlib
import functools
import sys
import threading

import keras
from keras.src.backend.common import global_state

_UNKNOWN = object()
_lock = threading.Lock()


class _Local(threading.local):
    run = None


class _Run:
    """What one block has learned."""

    def __init__(self):
        self.layers = {}  # id(layer) -> (layer, its _Direct or None)
        self.kept = {}  # (device, dtype, device of Keras) -> if Keras keeps such a tensor


_local = _Local()


@contextlib.contextmanager
def quick_calls():
    """Skip what Keras would check again. Does nothing on JAX and TensorFlow."""
    if _local.run is not None or not _is_possible():
        yield
        return
    short_cuts = _short_cuts()
    short_cuts.start()
    _local.run = _Run()
    try:
        yield
    finally:
        _local.run = None
        short_cuts.stop()


def _is_possible():
    if keras.backend.backend() != "torch":
        return False
    import torch

    return not (
        global_state.get_global_attribute("current_call_ctx")  # inside a layer
        or global_state.get_global_attribute("autocast_scope")
        or keras.distribution.distribution()
        or torch.nn.modules.module._has_any_global_hook()
        or torch.compiler.is_compiling()
        or torch.jit.is_tracing()
    )


def _training_default(layer):
    training = layer._call_signature.parameters.get("training")
    return None if training is None else training.default


class _Direct:
    """How to run a layer without ``Layer.__call__``."""

    def __init__(self, call, dtype):
        self.call = call
        self.dtype = dtype  # what floating point inputs are cast to, or None

    @classmethod
    def of(cls, layer, to_torch_dtype):
        """``None`` if ``Layer.__call__`` does more for ``layer`` than casting."""
        base = keras.layers.Layer
        training = _training_default(layer)
        hooks = (
            layer._forward_hooks,
            layer._forward_pre_hooks,
            layer._backward_hooks,
            layer._backward_pre_hooks,
            layer._compiled_call_impl,
        )
        if (
            not layer.built
            or getattr(layer.compute_mask, "__func__", None) is not base.compute_mask
            or type(layer).forward is not base.forward
            or layer._call_context_args != {"training"}
            or training not in (None, False)
            or layer.activity_regularizer is not None
            or layer._remat_mode
            or layer.compute_dtype != layer.variable_dtype
            or any(hooks)
            or getattr(layer, "_calibration_capture", None) is not None
        ):
            return None
        if training is False and any(
            _training_default(inner) not in (None, False)
            for inner in layer._flatten_layers(include_self=False)
        ):
            return None  # some versions of Keras hand this False to the inner layer
        is_quantized = getattr(layer, "quantization_mode", None) is not None
        casts = layer._convert_input_args and layer.autocast
        return cls(
            layer.quantized_call if is_quantized else layer.call,
            to_torch_dtype(layer.input_dtype) if casts else None,
        )


class _ShortCuts:
    """Puts the short cuts into Keras while at least one thread wants them."""

    def __init__(self, layer_call, functions):
        self.layer_call = layer_call  # made from a function that returns the normal one
        self.normal_call = None
        self.users = 0
        self.places = [
            (module, name, normal, quick)
            for module in _keras_modules()
            for name, value in vars(module).items()
            for normal, quick in functions
            if value is normal
        ]

    def start(self):
        layer_class = keras.layers.Layer
        with _lock:
            self.users += 1
            if self.users > 1:
                return
            # Loading a model replaces this method for a while too, perhaps in another
            # thread. So take what is there now, and later only put back our own.
            if layer_class.__call__ is not self.layer_call:
                self.normal_call = layer_class.__call__
                layer_class.__call__ = self.layer_call
            for module, name, _, quick in self.places:
                setattr(module, name, quick)

    def stop(self):
        layer_class = keras.layers.Layer
        with _lock:
            self.users -= 1
            if self.users:
                return
            if layer_class.__call__ is self.layer_call:
                layer_class.__call__ = self.normal_call
            for module, name, normal, _ in self.places:
                setattr(module, name, normal)


def _keras_modules():
    return [m for n, m in list(sys.modules.items()) if n.startswith("keras.src.") and m]


@functools.cache
def _short_cuts():
    import torch
    from keras.src.backend.common.keras_tensor import any_symbolic_tensors

    from zeromodels.conversion.zeroload.skeleton import torch_backend

    core = torch_backend("core")
    convert_to_tensor, get_device = core.convert_to_tensor, core.get_device
    standardize_dtype = keras.backend.standardize_dtype
    torch_dtypes = core.TORCH_DTYPES
    tensors = frozenset({torch.Tensor, torch.nn.Parameter})
    scalars = frozenset({type(None), bool, int, float, str})
    # None of these is a KerasTensor or holds one.
    plain = tensors | scalars | {keras.Variable, torch.Size, torch.dtype}
    get_attribute = global_state.get_global_attribute

    def is_ready(x, dtype, others):
        """Whether the normal way hands ``x`` to the layer as it is. ``others`` are the
        types allowed next to tensors."""
        kind = type(x)
        if kind in tensors:
            return (
                dtype is None or x.dtype == dtype or not x.is_floating_point()
            ) and getattr(x, "_keras_mask", None) is None
        if kind is tuple or kind is list:
            return all(is_ready(item, dtype, others) for item in x)
        return kind in others

    def cast(x, dtype):
        """``x`` as the layer gets it, or ``_UNKNOWN`` if that takes more than a cast."""
        if type(x) in tensors and getattr(x, "_keras_mask", None) is None:
            return x.to(dtype)
        return _UNKNOWN

    nothing = frozenset({type(None)})  # Keras refuses other values without a name

    def quick_layer_call(self, *args, **kwargs):
        run = _local.run
        if run is None:
            return short_cuts.normal_call(self, *args, **kwargs)
        _, direct = run.layers.get(id(self), (None, _UNKNOWN))
        if direct is _UNKNOWN:
            outputs = short_cuts.normal_call(self, *args, **kwargs)
            run.layers[id(self)] = self, _Direct.of(self, core.to_torch_dtype)
            return outputs
        if direct is None or get_attribute("autocast_scope") is not None:
            return short_cuts.normal_call(self, *args, **kwargs)
        context = get_attribute("current_call_ctx")
        if (
            (context is not None and context.get_value("training") is not None)
            or kwargs.get("training") is not None
            or kwargs.get("mask") is not None
        ):
            return short_cuts.normal_call(self, *args, **kwargs)
        inputs, named, dtype = args, kwargs, direct.dtype
        for i, x in enumerate(args):
            if not is_ready(x, dtype, nothing):
                x = cast(x, dtype)
                if x is _UNKNOWN:
                    return short_cuts.normal_call(self, *args, **kwargs)
                inputs = (*inputs[:i], x, *inputs[i + 1 :])
        for name, x in kwargs.items():
            if not is_ready(x, dtype, scalars):
                x = cast(x, dtype)
                if x is _UNKNOWN:
                    return short_cuts.normal_call(self, *args, **kwargs)
                named = {**named, name: x}
        return direct.call(*inputs, **named)

    def quick_any_symbolic_tensors(args=None, kwargs=None):
        for items in (args or (), kwargs.values() if kwargs else ()):
            for x in items:
                kind = type(x)
                if kind in plain:
                    continue
                if kind is tuple or kind is list:
                    if all(type(item) in plain for item in x):
                        continue
                return any_symbolic_tensors(args, kwargs)
        return False

    def quick_convert_to_tensor(x, dtype=None, *args, **kwargs):
        run = _local.run
        if run is None or type(x) not in tensors or args or kwargs:
            return convert_to_tensor(x, dtype, *args, **kwargs)
        if dtype is not None:
            if type(dtype) is not str or torch_dtypes.get(dtype) != x.dtype:
                return convert_to_tensor(x, dtype)
        kind = x.device, x.dtype, get_device()
        kept = run.kept.get(kind)
        if kept is None:  # Keras may move it, or make 32 bits of 64
            kept = run.kept[kind] = convert_to_tensor(x) is x
        return x if kept else convert_to_tensor(x, dtype)

    names = {}

    def quick_standardize_dtype(dtype):
        if type(dtype) is not str and type(dtype) is not torch.dtype:
            return standardize_dtype(dtype)  # None depends on `keras.config.floatx()`
        name = names.get(dtype)
        if name is None:
            name = names[dtype] = standardize_dtype(dtype)
        return name

    short_cuts = _ShortCuts(
        quick_layer_call,
        [
            (any_symbolic_tensors, quick_any_symbolic_tensors),
            (convert_to_tensor, quick_convert_to_tensor),
            (standardize_dtype, quick_standardize_dtype),
        ],
    )
    return short_cuts
