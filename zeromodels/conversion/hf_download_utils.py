"""Weights of a Hugging Face repo, for a converter."""

import collections.abc
import contextlib
import json
import re
import shutil
from concurrent.futures import ThreadPoolExecutor
from contextvars import ContextVar
from pathlib import Path

from huggingface_hub import constants, hf_hub_download, try_to_load_from_cache
from huggingface_hub.utils import EntryNotFoundError, LocalEntryNotFoundError

from zeromodels.conversion.zeroload.engine import read_array
from zeromodels.conversion.zeroload.sources import Checkpoint

DOWNLOADS = 8  # files at a time

_stream = ContextVar("stream", default=None)


@contextlib.contextmanager
def stream_scope(stream):
    """Set how :func:`open_hf_checkpoint` reads inside the block.

    ``True`` reads the weights straight from the Hub and writes nothing to disk.
    ``False`` downloads the files to the Hugging Face cache first. ``None`` does that
    too, unless they do not fit on the disk.
    """
    token = _stream.set(stream)
    try:
        yield
    finally:
        _stream.reset(token)


def open_hf_checkpoint(hf_id, token=None, revision=None):
    """The weights of a Hub repo as ``{name: array}``, for a converter.

    Safetensors give a :class:`~zeromodels.conversion.zeroload.Checkpoint`, which has
    read nothing but the headers. A legacy ``.bin`` checkpoint gives a dict of real
    arrays. In order of preference: ``model.safetensors``, its sharded form,
    ``pytorch_model.bin``, its sharded form.
    """
    stream = _stream.get()
    if stream:
        return Checkpoint(hf_id, revision or "main", token)
    files = _download(hf_id, token, revision, may_stream=stream is None)
    if files is None:
        return Checkpoint(hf_id, revision or "main", token)
    if not files[0].endswith(".safetensors"):
        return load_bin_state_dict(files)
    # Next to the weights, it tells how they are packed.
    with contextlib.suppress(EntryNotFoundError):
        commit = snapshot_commit(files[0])
        hf_hub_download(hf_id, "config.json", token=token, revision=commit)
    return Checkpoint(Path(files[0]).parent)


def snapshot_commit(path):
    """The commit that a file in the Hugging Face cache belongs to, or ``None``."""
    folder = Path(path).parent.name
    return folder if re.fullmatch(r"[0-9a-f]{40}", folder) else None


def download_hf_state_dict(hf_id, token=None, revision=None):
    """The weights of a Hub repo as ``{name: numpy array}``, for a conversion script.

    The arrays are real, and as the checkpoint stores them. Those of a safetensors
    checkpoint are read when they are looked up, and not kept.
    """
    files = _download(hf_id, token, revision)
    if files[0].endswith(".safetensors"):
        return _Arrays(Checkpoint(Path(files[0]).parent, raw=True))
    return load_bin_state_dict(files)


class _Arrays(collections.abc.Mapping):
    def __init__(self, checkpoint):
        self._checkpoint = checkpoint

    def __getitem__(self, name):
        source = self._checkpoint
        return read_array(source[name], source.files, source.reader)

    def __contains__(self, name):  # the inherited one reads the array
        return name in self._checkpoint

    def __iter__(self):
        return iter(self._checkpoint)

    def __len__(self):
        return len(self._checkpoint)


def _download(hf_id, token, revision, may_stream=False):
    """Local paths of the weight files, all of one commit. ``None`` if ``may_stream``
    and the disk has no room for them."""
    missing = []

    def fetch(name):
        try:
            return hf_hub_download(hf_id, name, token=token, revision=revision)
        except EntryNotFoundError as error:
            missing.append(error)

    for name in ("model.safetensors", "pytorch_model.bin"):
        path = fetch(name)
        if path:
            return [path]
        index = fetch(f"{name}.index.json")
        if index:
            break
    else:
        for error in missing:
            if isinstance(error, LocalEntryNotFoundError):
                raise error  # the Hub could not be reached
        raise FileNotFoundError(
            f"No supported weights file found in HF repo '{hf_id}'. "
            f"Expected one of: model.safetensors, model.safetensors.index.json, "
            f"pytorch_model.bin, pytorch_model.bin.index.json."
        )

    content = json.loads(Path(index).read_text("utf-8"))
    shards = sorted(set(content["weight_map"].values()))
    commit = snapshot_commit(index) or revision
    if may_stream and name == "model.safetensors":
        todo = [s for s in shards if not _is_cached(hf_id, s, commit)]
        total = content.get("metadata", {}).get("total_size", 0)
        size, free = total * len(todo) / len(shards), _free_disk()
        if size > free:
            print(
                f"{hf_id}: {size / 1e9:.0f} GB to download and {free / 1e9:.0f} GB of "
                "free disk space, so the weights are streamed without a copy on disk."
            )
            return None

    def download(shard):
        return hf_hub_download(hf_id, shard, token=token, revision=commit)

    with ThreadPoolExecutor(DOWNLOADS) as pool:
        return list(pool.map(download, shards))


def _is_cached(hf_id, name, commit):
    return isinstance(try_to_load_from_cache(hf_id, name, revision=commit), str)


def _free_disk():
    folder = Path(constants.HF_HUB_CACHE)
    while not folder.exists():
        folder = folder.parent
    return shutil.disk_usage(folder).free


def load_bin_state_dict(paths):
    """Eagerly load legacy ``.bin`` pickle shards to a ``{name: numpy}`` dict.

    Pickle checkpoints have no mmap / lazy path, so they are read in full on CPU
    (``weights_only=True``: no arbitrary code execution). torch is conversion-only
    here and never touches CUDA. bf16 / fp8 tensors are upcast to float32 first,
    since ``torch.bfloat16`` / ``float8`` have no numpy dtype and ``.numpy()`` on
    them raises ``TypeError: Got unsupported ScalarType``.
    """
    import torch

    def to_numpy(v):
        if not hasattr(v, "cpu"):
            return v
        if v.dtype == torch.bfloat16 or "float8" in str(v.dtype):
            v = v.float()
        return v.cpu().numpy()

    state = {}
    for path in paths:
        shard = torch.load(path, map_location="cpu", weights_only=True)
        state.update({k: to_numpy(v) for k, v in shard.items()})
    return state
