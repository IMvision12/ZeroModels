"""Keep a converted model in a file that JAX and TensorFlow use as it is.

A checkpoint has the layout of torch, where most weights are turned compared to Keras.
Torch can work with a turned weight, so there a variable may simply use the checkpoint
(``keras_weights._link``). TensorFlow cannot, and on JAX it makes the model slow.

A *ready file* has the bytes that the variables would have: converted, in the dtype of
the model, each weight at an address that both frameworks accept. To load it is to map
it into memory. The system reads a page when it is first used, and may drop it when
memory is short, to read it again later. Whatever is written to a variable goes to a
private copy of the page, never to the file.

The name of the file has a hash of everything that decides what is in it: which bytes of
which checkpoint go where, and what happens to them on the way. With another dtype,
another commit or a corrected converter there is another file. Nothing in it needs an
index, because the same facts give the address of each weight.
"""

import hashlib
import json
import os
import re
import shutil
import warnings
from pathlib import Path

import keras
import numpy as np
from tqdm import tqdm

from zeromodels.conversion.zeroload.engine import ArraySink, Stats
from zeromodels.conversion.zeroload.plan import Plan
from zeromodels.conversion.zeroload.skeleton import torch_backend
from zeromodels.conversion.zeroload.staging import ALIGNMENT
from zeromodels.conversion.zeroload.trace import TracedArray

FORMAT = 1  # change it when the same plan has to give another file
SMALL = 4096  # bytes; not worth sharing
STAGED = 512 << 20  # bytes of weights waiting to be written
MINIMUM = 100 << 20  # bytes; a smaller model gets no file unless someone asks for it


def folder():
    """Where ready files are. It is safe to delete them while no model uses them."""
    from huggingface_hub import constants

    return Path(constants.HF_HOME) / "zeromodels"


def share(variable, array):
    """``array`` as a tensor for ``variable``, on the current device. On the CPU the
    tensor uses the memory of the array where it can (on JAX and TensorFlow if it is
    aligned). Do not write to it afterwards."""
    backend = keras.backend.backend()
    if backend == "torch":
        tensor = _share_with_torch(array)
        if tensor is not None and tensor.dtype == _torch_dtype(variable):
            return tensor.to(torch_backend("core").get_device())
    if array.nbytes >= SMALL and array.ctypes.data % ALIGNMENT == 0:
        if backend == "jax":
            import jax

            return jax.device_put(array)
        if backend == "tensorflow":
            tensor = _share_with_tensorflow(array)
            if tensor is not None:
                return tensor
    return variable._convert_to_tensor(array, dtype=variable._dtype)


def _torch_dtype(variable):
    return torch_backend("core").to_torch_dtype(variable._dtype)


def _share_with_torch(array):
    """Keras would copy the array first, and send bfloat16 to the GPU as float32."""
    import torch

    try:
        if array.dtype.name == "bfloat16":  # torch does not know the one of numpy
            return torch.from_numpy(array.view("int16")).view(torch.bfloat16)
        return torch.from_numpy(array)
    except TypeError:
        return None  # a dtype that only one of the two has


def _share_with_tensorflow(array):
    import tensorflow as tf

    from_dlpack = tf.experimental.dlpack.from_dlpack
    try:
        if array.dtype.name == "bfloat16":  # numpy cannot describe it to others
            return tf.bitcast(
                from_dlpack(array.view("uint16").__dlpack__()), tf.bfloat16
            )
        return from_dlpack(array.__dlpack__())
    except (BufferError, TypeError, ValueError, tf.errors.OpError):
        return None  # a dtype that DLPack does not have


def load_ready(plan, variables, auto=False, **kwargs):
    """Let ``variables`` use the ready file of ``plan``. If there is none it is made,
    which reads the checkpoint once.

    With ``auto`` nobody asked for the file. Then this does nothing where it does not
    help or there is little room for it, and a file that cannot be written is no error.

    The weights in the file are taken out of ``plan``. ``kwargs`` go to
    ``engine.load``. Returns the engine's ``Stats``.
    """
    if auto and not _is_on_cpu():
        return Stats()
    weights = {
        name: array
        for name, array in plan.items()
        if isinstance(array, TracedArray)
        and array.size
        and variables[name]._value is None
    }
    if not weights:
        return Stats()
    starts, size = {}, 0
    for name, array in weights.items():
        starts[name] = size
        size += -(-array.nbytes // ALIGNMENT) * ALIGNMENT
    part = Plan(weights, plan.files, reader=plan.reader)
    path = folder() / f"{_label(plan.files[0].uri)}-{_digest(part)}.weights"
    if auto and not path.exists():
        if not _is_welcome(plan.files, size):
            return Stats()
        tqdm.write(
            f"Keeping the converted model in {path.parent} ({size / 1e9:.1f} GB), so "
            "that the next loads are fast. Pass ready_file=False to do without."
        )
    try:
        stats = _make(path, part, starts, size, **kwargs)
        data = np.memmap(path, "uint8", mode="c")  # copy-on-write
    except (OSError, NotImplementedError) as error:  # the latter: no file locks
        if not auto:
            raise
        warnings.warn(
            f"The converted model could not be kept on disk: {error}", stacklevel=2
        )
        return Stats()
    for name, array in weights.items():
        value = np.ndarray(array.shape, array.dtype, data, starts[name])
        variables[name]._initialize(share(variables[name], value))
        variables[name]._initializer = None
        stats.bytes_linked += array.nbytes
        del plan[name]
    return stats


def _is_on_cpu():
    if keras.backend.backend() == "jax":
        import jax

        return jax.default_backend() == "cpu"
    import tensorflow as tf

    return not tf.config.get_visible_devices("GPU")


def _is_welcome(files, size):
    """Whether to make a file of ``size`` bytes that nobody asked for. Not when the
    weights are streamed, which is what people do to keep them off the disk."""
    if size < MINIMUM or any("://" in file.uri for file in files):
        return False
    place = folder()
    while not place.exists():
        place = place.parent
    return size <= shutil.disk_usage(place).free / 2


def _make(path, plan, starts, size, **kwargs):
    """Write ``plan`` to ``path``, unless that was done before."""
    from filelock import FileLock

    def is_complete():
        return path.exists() and path.stat().st_size == size

    if is_complete():
        return Stats()
    path.parent.mkdir(parents=True, exist_ok=True)
    with FileLock(f"{path}.lock"):
        if is_complete():  # another process made it in the meantime
            return Stats()
        free = shutil.disk_usage(path.parent).free
        if size > free:
            raise OSError(
                f"A ready file of {size / 1e9:.1f} GB does not fit in {path.parent}, "
                f"which has {free / 1e9:.1f} GB of free space. Make room, set HF_HOME "
                "to a folder on a larger disk, or load without `ready_file`."
            )
        unfinished = Path(f"{path}.part")
        try:
            with open(unfinished, "wb") as file:
                file.truncate(size)
                kwargs["memory"] = min(kwargs.get("memory", STAGED), STAGED)
                stats = plan.load(_FileSink(file, starts), **kwargs)
                file.flush()
                os.fsync(file.fileno())  # a complete name must mean complete content
            os.replace(unfinished, path)
        except BaseException:
            unfinished.unlink(missing_ok=True)
            raise
    return stats


class _FileSink(ArraySink):
    staged = True

    def __init__(self, file, starts):
        self.file, self.starts = file, starts

    def close(self, name, array):
        self.file.seek(self.starts[name])
        self.file.write(array.reshape(-1).view("uint8").data)


def _label(uri):
    """A name for people: the repo, or the folder of a local checkpoint."""
    uri = uri.replace("\\", "/")
    repo = re.search(r"/models--([^/]+)/snapshots/|^hf://([^@]+)@", uri)
    name = (repo[1] or repo[2]) if repo else uri.rpartition("/")[0].rpartition("/")[2]
    return re.sub(r"[^\w.-]+", "--", name)[:80]


def _digest(plan):
    """A hash of everything that decides which bytes the file has."""
    tensors = {}

    def number(tensor):
        if tensor is not None and tensor not in tensors:
            code = tensor.code
            tensors[tensor] = None  # keeps its place while the scale gets a number
            tensors[tensor] = [
                len(tensors),
                tensor.file,
                tensor.offset,
                tensor.shape,
                tensor.dtype.name,
                code and [code.scheme, code.block, number(code.scale)],
            ]
        return tensor and tensors[tensor][0]

    weights = [
        [
            name,
            array.shape,
            array.dtype.name,
            [
                [number(p.tensor), p.offset, p.start, p.shape, p.strides, p.ops]
                for p in array.pieces
            ],
        ]
        for name, array in plan.items()
    ]
    files = [_identity(file) for file in plan.files]
    facts = json.dumps([FORMAT, files, list(tensors.values()), weights], default=str)
    return hashlib.sha256(facts.encode()).hexdigest()[:16]


def _identity(file):
    """What a file is, wherever it is: a commit never changes."""
    uri = file.uri.replace("\\", "/")
    commit = re.search(r"(?:/snapshots/|^hf://[^@]+@)([0-9a-f]{40})/(.+)$", uri)
    if commit:
        return commit[1], commit[2], file.size
    return uri, file.size, file.etag
