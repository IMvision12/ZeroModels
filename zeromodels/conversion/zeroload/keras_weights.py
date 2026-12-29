"""Build Keras models without weights, and stream the weights into them.

Three things make this cheap:

* ``skeleton.skeleton`` builds a model whose variables have a shape but no memory.
* :func:`compile_model` runs a weight converter on that skeleton and records which
  checkpoint bytes it assigns to each variable.
* :func:`load_weights` allocates each variable once and fills it. On torch with a CPU
  model the network writes into the variable's own memory; elsewhere a weight is
  assembled in RAM and handed to the backend. That keeps the memory if the model is on
  the CPU too. If it is on a GPU, the next weights use the memory again
  (:mod:`~zeromodels.conversion.zeroload.staging`).

On torch with a CPU model, a weight that a local file already has in the right dtype is
not even copied: the variable uses the file (:func:`_link`). On JAX and TensorFlow this
takes a file of its own, which :mod:`~zeromodels.conversion.zeroload.ready` makes.
"""

import contextlib
import warnings
from collections import defaultdict, deque

import keras
import numpy as np

from zeromodels.conversion.zeroload.engine import MEMORY, ArraySink, Stats, items
from zeromodels.conversion.zeroload.kernels import as_dtype
from zeromodels.conversion.zeroload.plan import Plan
from zeromodels.conversion.zeroload.ready import load_ready, share
from zeromodels.conversion.zeroload.skeleton import torch_backend
from zeromodels.conversion.zeroload.sources import Checkpoint
from zeromodels.conversion.zeroload.staging import PIN_FROM, Staging
from zeromodels.conversion.zeroload.trace import Canvas, TracedArray, tracing

UNUSED_WARNING = 0.05  # warn when more than this part of a checkpoint is not used
KEEP = 64 << 20  # bytes of computed weights that a plan may store
SENDING = 1 << 30  # bytes that JAX may be copying to the GPU in the background


@contextlib.contextmanager
def dtype_policy(dtype):
    """Build under a dtype policy. ``None`` leaves the current one."""
    previous = keras.config.dtype_policy()
    if dtype is not None:
        keras.config.set_dtype_policy(dtype)
    try:
        yield
    finally:
        keras.config.set_dtype_policy(previous)


def named_weights(model):
    """``{path: variable}`` in ``model.weights`` order. A path that appears again gets
    ``#2``, ``#3``, ..."""
    out = {}
    for variable in model.weights:
        name, count = variable.path, 1
        while name in out:
            count += 1
            name = f"{variable.path}#{count}"
        out[name] = variable
    return out


@contextlib.contextmanager
def _capture_assign(on_values):
    """Collect ``{id(variable): TracedArray}`` instead of assigning. Real arrays, which
    a converter computed, go to ``on_values(variable, array)``."""
    assigned = {}

    def assign(variable, value):
        if isinstance(value, Canvas):
            value = value.settle()
        if not hasattr(value, "shape"):
            value = np.asarray(value)
        if tuple(value.shape) != tuple(variable.shape):
            raise ValueError(
                f"Cannot assign an array of shape {tuple(value.shape)} to "
                f"{variable.path} of shape {tuple(variable.shape)}."
            )
        dtype = as_dtype(variable.dtype)
        if isinstance(value, TracedArray):
            assigned[id(variable)] = value.astype(dtype)
        else:
            assigned.pop(id(variable), None)
            on_values(variable, keras.ops.convert_to_numpy(value).astype(dtype))
        return value

    inherited = "assign" not in vars(keras.Variable)
    original = keras.Variable.assign
    keras.Variable.assign = assign
    try:
        yield assigned
    finally:
        if inherited:
            del keras.Variable.assign
        else:
            keras.Variable.assign = original


def compile_model(model, convert, checkpoint, meta=None, fill=False):
    """The plan of ``convert(model, checkpoint)``, reading only checkpoint headers.

    A weight that the converter computes, rather than moves, does need its values. A
    small one is stored in the plan. Large ones are listed in ``Plan.computed``, for
    :func:`load_weights` to compute again.

    Args:
        model: A built model, normally a :func:`skeleton`. It is not modified.
        convert: An existing converter: a function that takes the model and a
            ``{name: array}`` checkpoint and calls ``variable.assign``.
        checkpoint: A ``sources.Checkpoint``. With ``fill`` it may also be a dict of
            real arrays.
        meta: JSON to keep in the plan.
        fill: Put computed weights straight into ``model``, and leave them out of the
            plan. For when the plan is only used to load this model.
    """
    names = {id(v): name for name, v in named_weights(model).items()}
    sink = _sink(named_weights(model)) if fill else None
    constants, computed, room = {}, {}, KEEP

    def on_values(variable, array):
        nonlocal room
        if id(variable) not in names:
            raise ValueError(f"{variable.path} is not in `model.weights`.")
        constants.pop(id(variable), None)
        if fill:
            _put(sink, names[id(variable)], array)
        elif array.nbytes <= room:
            room -= array.nbytes
            constants[id(variable)] = array
        else:
            computed[id(variable)] = names[id(variable)]

    with tracing(), _capture_assign(on_values) as assigned:
        convert(model, checkpoint)
    strangers = assigned.keys() - names.keys()
    if strangers:
        raise ValueError(
            f"The converter assigned {len(strangers)} variables that are not in "
            "`model.weights`."
        )
    values = constants | assigned
    weights = {name: values[key] for key, name in names.items() if key in values}
    if fill and not isinstance(checkpoint, Checkpoint):
        return Plan({}, [], meta)
    if not fill:
        _check_unused(weights, checkpoint)
    if computed:
        warnings.warn(
            f"{len(computed)} weights are computed by the converter, not just moved. "
            "They are computed again on every load, by the converter itself.",
            stacklevel=2,
        )
    return Plan(
        weights,
        checkpoint.files,
        meta,
        reader=checkpoint.reader,
        computed=[name for key, name in computed.items() if key not in assigned],
    )


def _put(sink, name, array):
    out = sink.open(name, array.shape, array.dtype)
    out[...] = array
    sink.close(name, out)


def _compute(model, plan, convert, sink):
    """Run the converter for the weights in ``plan.computed``. The others are traced
    again, which costs no reading, and ignored."""
    names = {id(v): name for name, v in named_weights(model).items()}
    missing = set(plan.computed)

    def on_values(variable, array):
        name = names.get(id(variable))
        if name in plan.computed:
            _put(sink, name, array)
            missing.discard(name)

    checkpoint = Checkpoint.reopen(plan.files, plan.reader, plan.meta.get("config"))
    with tracing(), _capture_assign(on_values):
        convert(model, checkpoint)
    if missing:
        raise ValueError(f"The converter did not compute {sorted(missing)[:4]}.")


def _check_unused(weights, checkpoint):
    """Warn when much of the checkpoint goes nowhere: usually a model whose layers were
    not all built, or built with the wrong config."""
    if checkpoint.bytes_computed:
        return  # what a computation read is not on record
    unused = checkpoint.unused(weights.values())
    size = sum(checkpoint[name].nbytes for name in unused)
    if size > UNUSED_WARNING * checkpoint.nbytes:
        names = ", ".join(unused[:4]) + (", ..." if len(unused) > 4 else "")
        warnings.warn(
            f"{size / checkpoint.nbytes:.0%} of the checkpoint ({len(unused)} tensors) "
            f"is not used by the model: {names}",
            stacklevel=3,
        )


def load_weights(model, plan, convert=None, link=True, ready=False, **kwargs):
    """Stream ``plan`` into ``model`` and return the engine's ``Stats``.

    Variables of a skeleton that the plan does not have (a rotary table, a seed) get
    their own initializer. ``convert`` is the converter the plan was made with; it is
    needed for a plan with ``computed`` weights. ``link=False`` copies every weight,
    also where :func:`_link` could do without. ``ready=True`` keeps the converted model
    on disk for the next load, and uses it from there (JAX and TensorFlow). ``None``
    does so where it helps: see ``ready.load_ready``.
    ``kwargs`` go to ``engine.load``.
    """
    if plan.computed and convert is None:
        raise ValueError(
            f"{len(plan.computed)} weights of this plan have to be computed: pass "
            "`convert`, the converter it was made with."
        )
    variables = named_weights(model)
    weights = {}
    for name, array in plan.items():
        variable = variables.get(name)
        if variable is None or tuple(variable.shape) != tuple(array.shape):
            shape = None if variable is None else tuple(variable.shape)
            raise ValueError(
                f"The plan has {name} of shape {tuple(array.shape)} but the model has "
                f"{shape}. Build the model with the config the plan was made from."
            )
        weights[name] = array.astype(as_dtype(variable.dtype))
    size = sum(array.nbytes for array in weights.values())
    computed = plan.computed
    sink = _sink(variables, size, kwargs.get("memory", MEMORY))
    if computed:
        _compute(model, plan, convert, sink)
    plan = Plan(weights, plan.files, reader=plan.reader)
    before = Stats()
    if ready is not False and keras.backend.backend() != "torch":
        before = load_ready(plan, variables, auto=ready is None, **kwargs)
    elif link and isinstance(sink, _TorchCpuSink):
        before.bytes_linked = _link(plan, variables)
    linked, progress = before.bytes_linked, kwargs.get("progress")
    if linked and progress:
        progress(linked, linked + plan.nbytes)
        kwargs["progress"] = lambda n, total: progress(linked + n, linked + total)
    try:
        stats = plan.load(sink, **kwargs)
    finally:
        sink.finish()
    stats.add(before)
    for variable in (*variables.values(), *model.variables):
        if variable._value is None:
            variable._deferred_initialize()
    if keras.backend.backend() == "torch":
        # What Keras does after `build`, but not for variables without a value. Without
        # it `model.parameters()` misses weights that share a path.
        for layer in model._flatten_layers():
            layer._track_variables()
    return stats


def _link(plan, variables):
    """Let variables use their bytes in the checkpoint, instead of a copy of them.

    The file is mapped into memory: the system reads a page when it is first used, and
    may drop it when memory is short, to read it again later. Transformers loads its
    models like this too. Whatever is written to a variable goes to a private copy of
    the page, never to the file.

    This works for a weight that is a regular part of one tensor of a local file, in the
    dtype of the model. It may be transposed, as most are: the variable then gets the
    strides that a transposed tensor has. Such weights are taken out of ``plan``; the
    others stay there, to be copied. Returns the number of bytes linked.
    """
    import torch

    to_torch_dtype = torch_backend("core").to_torch_dtype
    maps, used, linked = {}, defaultdict(list), 0
    for name, array in list(plan.items()):
        variable = variables[name]
        if variable._value is not None or not _is_linkable(array):
            continue
        (piece,), dtype = array.pieces, to_torch_dtype(variable._dtype)
        tensor, (low, high) = piece.tensor, items(piece)
        if dtype.itemsize != array.itemsize:
            continue
        # Two variables must not share memory: a change to one would change the other.
        others = used[tensor.file, tensor.offset]
        if any(low < stop and start < high for start, stop in others):
            continue
        if tensor.file not in maps:
            maps[tensor.file] = _map(plan.files[tensor.file], plan.reader)
        if maps[tensor.file] is None:
            continue
        data = maps[tensor.file][tensor.offset : tensor.offset + tensor.size]
        data = data.view(dtype)
        start = data.storage_offset() + piece.offset
        data = torch.as_strided(data, array.shape, piece.strides, start)
        _set_torch_value(variable, data)
        others.append((low, high))
        linked += array.nbytes
        del plan[name]
    return linked


def _is_linkable(array):
    if not isinstance(array, TracedArray) or not array.size or len(array.pieces) != 1:
        return False
    piece = array.pieces[0]
    return (
        not piece.ops
        and not piece.tensor.code
        and piece.tensor.offset % array.itemsize == 0
        # torch has no negative strides, and a stride of 0 repeats the same item.
        and all(
            s > 0 or (s == 0 and n == 1) for n, s in zip(array.shape, piece.strides)
        )
    )


def _map(file, reader):
    """The bytes of a local file as a torch tensor that reads them when they are used,
    or ``None`` where that is not possible."""
    import torch

    if file.uri.startswith(("hf://", "https://", "http://")):
        return None
    reader.open(file, 0, 0)  # raises if the file is not the one the plan was made of
    try:
        # Mode "c" is copy-on-write.
        return torch.from_numpy(np.asarray(np.memmap(file.uri, "uint8", mode="c")))
    except OSError:
        return None


def _set_torch_value(variable, tensor):
    import torch

    trainable = variable.trainable and tensor.is_floating_point()
    variable._initialize(torch.nn.Parameter(tensor, requires_grad=trainable))
    variable._initializer = None


def _sink(variables, size=0, memory=MEMORY):
    """Where the weights go. ``size`` is how many bytes will come, if that is known."""
    if keras.backend.backend() == "torch":
        if str(torch_backend("core").get_device()) == "cpu":
            return _TorchCpuSink(variables)
    return _VariableSink(variables, size, memory)


class _VariableSink(ArraySink):
    staged = True

    def __init__(self, variables, size=0, memory=MEMORY):
        self.variables = variables
        if keras.backend.backend() == "jax":
            memory += SENDING
        self.staging = Staging(memory, pin=size >= PIN_FROM and _is_on_cuda())
        self.sending, self.sent = 0, deque()  # JAX only: bytes, and which arrays

    def open(self, name, shape, dtype):
        return self.staging.empty(shape, dtype)

    def close(self, name, array):
        variable = self.variables[name]
        if variable._value is None:
            variable._initialize(share(variable, array))
            variable._initializer = None
        else:
            variable.assign(array)
        if keras.backend.backend() == "jax":
            self._limit(variable._value, array.nbytes)

    def _limit(self, value, size):
        """JAX copies in the background, and the memory is in use until then."""
        self.sent.append((value, size))
        self.sending += size
        while self.sending > SENDING:
            value, size = self.sent.popleft()
            value.block_until_ready()
            self.sending -= size

    def finish(self):
        self.sent.clear()
        self.staging.close()


def _is_on_cuda():
    if keras.backend.backend() != "torch":
        return False
    return str(torch_backend("core").get_device()).startswith("cuda")


class _TorchCpuSink(ArraySink):
    """Fills the memory of the variables themselves."""

    def __init__(self, variables):
        self.variables = variables

    def open(self, name, shape, dtype):
        import torch

        variable = self.variables[name]
        if variable._value is None:
            torch_dtype = torch_backend("core").to_torch_dtype(variable._dtype)
            _set_torch_value(variable, torch.empty(shape, dtype=torch_dtype))
        tensor = variable._value.detach()
        if not tensor.is_contiguous():  # a linked weight, now loaded again
            return super().open(name, shape, dtype)
        flat = tensor.reshape(-1).view(torch.uint8).numpy()
        return flat.view(dtype).reshape(shape)

    def close(self, name, array):
        import torch

        tensor = self.variables[name]._value.detach()
        if not tensor.is_contiguous():
            data = torch.from_numpy(array.reshape(-1).view("uint8")).view(tensor.dtype)
            tensor.copy_(data.reshape(array.shape))
