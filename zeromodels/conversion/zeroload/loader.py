"""Load a checkpoint into a ZeroModels class with its own converter.

:func:`build_and_load` is what ``from_weights`` uses. :func:`compile` and :func:`load`
do the same in two steps, with a weight map in between that can be saved and shared.
"""

import contextlib
import os
from collections import Counter

from tqdm import tqdm

from zeromodels.conversion.hf_config import flat_rope_config
from zeromodels.conversion.zeroload.keras_weights import (
    compile_model,
    dtype_policy,
    load_weights,
)
from zeromodels.conversion.zeroload.plan import Plan
from zeromodels.conversion.zeroload.skeleton import (
    build_all,
    check_built,
    skeleton,
    unbuilt,
)
from zeromodels.conversion.zeroload.sources import Checkpoint


def build_and_load(build, convert, checkpoint, **options):
    """The model that ``build()`` returns, with its weights from ``checkpoint``.

    Args:
        build: Makes the model. Its variables get their memory when their weights come.
        convert: ``convert(model, state_dict)``, an ordinary converter.
        checkpoint: A ``Checkpoint``, or a ``{name: array}`` dict.
        options: ``link`` and ``ready`` of ``load_weights``, and ``workers``,
            ``memory`` and ``progress`` of ``engine.load``. Without ``progress`` there
            is a progress bar.
    """
    model = build_skeleton(build)
    plan = compile_model(model, convert, checkpoint, fill=True)
    if "progress" in options or not plan:
        load_weights(model, plan, **options)
        return model
    with tqdm(
        total=plan.nbytes, desc="Loading weights", unit="B", unit_scale=True
    ) as bar:

        def progress(placed, total):
            bar.update(placed - bar.n)

        load_weights(model, plan, progress=progress, **options)
    return model


def build_skeleton(build):
    """``build()`` with variables that have no memory yet, and every layer built."""
    with skeleton():
        model = build()
        if not model.built and hasattr(model, "build_for_transfer"):
            model.build_for_transfer()
        if not model.built or not model.weights:
            raise NotImplementedError(
                f"{type(model).__name__} creates its weights on the first call, so "
                "there is nothing to load into yet. Create them in the constructor, or "
                "in a `build_for_transfer` method."
            )
        if unbuilt(model) and hasattr(model, "_inputs_struct"):
            build_all(model)
    check_built(model)
    return model


def compile(
    cls, source, revision="main", dtype=None, token=None, packed=False, **kwargs
):
    """The weight map of a Hugging Face checkpoint for the ZeroModels class ``cls``.

    Reads the checkpoint's headers, not its weights. The map can be made on any Keras
    backend and used on another.

    Args:
        cls: A ZeroModels model class that supports ``hf:`` loading.
        source: ``"org/repo"`` or a local folder with ``config.json``.
        revision: Branch, tag or commit. The map always records the commit.
        dtype: dtype of the model. Defaults to the checkpoint's own.
        packed: Keep a quantized checkpoint quantized, with the layers ZeroModels has
            for its format (GPT-OSS). Otherwise the weights are unpacked to ``dtype``,
            as ``cls.from_weights("hf:...")`` does.
        kwargs: Constructor arguments that override the checkpoint's config.
    """
    checkpoint, meta = _open(cls, source, revision, dtype, token, packed, kwargs)
    with _scope(meta):
        model = build_skeleton(_builder(cls, meta))
    return compile_model(model, cls.transfer_from_hf, checkpoint, meta)


def load(cls, source, dtype=None, token=None, revision="main", packed=False, **options):
    """A ``cls`` model with its weights, streamed straight into place.

    Args:
        cls: The ZeroModels class.
        source: A ``.zmap`` file, a :class:`Plan`, or anything :func:`compile` accepts.
        dtype: dtype of the model. Defaults to that of the map.
        packed: As in :func:`compile`. A map already has this decided.
        options: ``link`` and ``ready`` of ``load_weights``, and ``workers``,
            ``memory`` and ``progress`` of ``engine.load``. Others override the model's
            config.
    """
    names = ("link", "ready", "workers", "memory", "progress")
    engine = {name: options.pop(name) for name in names if name in options}
    if isinstance(source, Plan):
        plan = source
    elif str(source).endswith(".zmap") and os.path.isfile(source):
        plan = Plan.open(source, token)
    else:
        checkpoint, meta = _open(cls, source, revision, dtype, token, packed, options)
        with _scope(meta):
            return build_and_load(
                _builder(cls, meta), cls.transfer_from_hf, checkpoint, **engine
            )
    if plan.meta.get("model_class") != cls.__name__:
        raise ValueError(
            f"This map is for {plan.meta.get('model_class')}, not {cls.__name__}."
        )
    meta = plan.meta | {"kwargs": plan.meta["kwargs"] | options}
    if dtype is not None:
        meta["dtype"] = dtype
    with _scope(meta):
        model = build_skeleton(_builder(cls, meta))
        load_weights(model, plan, cls.transfer_from_hf, **engine)
    return model


def _open(cls, source, revision, dtype, token, packed, kwargs):
    """The checkpoint, and what a map has to remember to build the model again."""
    checkpoint = Checkpoint(source, revision, token)
    if checkpoint.config is None:
        raise ValueError(f"{source} has no config.json.")
    cls.assert_hf_model_type(str(source), checkpoint.config)
    return checkpoint, {
        "model_class": cls.__name__,
        "config": checkpoint.config,
        "kwargs": kwargs,
        "dtype": dtype or _native_dtype(checkpoint),
        "packed": packed,
    }


@contextlib.contextmanager
def _scope(meta):
    from zeromodels.base.base_mixin import inference_scope

    with inference_scope(), dtype_policy(meta["dtype"]):
        yield


def _builder(cls, meta):
    def build():
        config = cls.config_from_hf(flat_rope_config(meta["config"]))
        model = cls(**config | meta["kwargs"])
        if meta["packed"]:
            quantization = meta["config"].get("quantization_config")
            if not quantization:
                raise ValueError("This checkpoint is not quantized: nothing to pack.")
            model = cls._apply_quantization_config(model, quantization)
        return model

    return build


def _native_dtype(checkpoint):
    if checkpoint.coded:
        return "bfloat16"  # nothing stored in 8 bits needs more
    sizes = Counter()
    for array in checkpoint.values():
        if array.dtype.name in ("float16", "bfloat16", "float32"):
            sizes[array.dtype.name] += array.nbytes
    return sizes.most_common(1)[0][0] if sizes else "bfloat16"
