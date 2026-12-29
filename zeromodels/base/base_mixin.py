import contextlib
import importlib
import inspect
import json
import os
import sys
import urllib.request
import warnings
from contextvars import ContextVar
from typing import NamedTuple, Optional

import keras
from huggingface_hub import hf_hub_download

from zeromodels.base import base_attention
from zeromodels.conversion.file_downloader import (
    download_weights,
    is_huggingface_url,
)
from zeromodels.conversion.hf_config import flat_rope_config
from zeromodels.conversion.hf_download_utils import (
    open_hf_checkpoint,
    snapshot_commit,
    stream_scope,
)
from zeromodels.conversion.weight_transfer_util import (
    skip_mismatched_weights,
)
from zeromodels.conversion.zeroload import Checkpoint, build_and_load

_HF_PREFIX = "hf:"
_ready_file = ContextVar("ready_file", default=None)


class CheckpointSource(NamedTuple):
    """Declares that this class loads its pretrained weights out of a DIFFERENT (bigger)
    class's hosted checkpoint, instead of reading the repo's weights file directly.

    One mechanism serves two families (see :meth:`WeightLoadingMixin.\
_load_from_checkpoint_source`):

    * encoder families (BERT / RoBERTa / DeBERTa): the hosted file is a SUPERSET
      (``*MaskedLM`` + pooler); the encoder and task heads copy their subset out by
      counter-stripped path suffix (``match="suffix"``). The superset class lives in the
      same module unless ``module`` says otherwise; ``build_kwargs`` build it as the full
      reference (e.g. ``{"add_pooler": True}``).
    * multimodal families (VLMs): the hosted file is the full ``*ConditionalGenerate``
      (declared in its ``zm_config.json``); a text head copies its backbone out by full
      post-root path (``match="path"``), dropping the vision / audio towers. ``module`` is
      the full class's import path; the source fires only when a repo declares that class.

    ``match`` picks the copy strategy (the two are NOT interchangeable: encoders collide on
    bare suffixes so they need the short counter-stripped key; VLM decoders repeat suffixes
    across layers so they need the full path).
    """

    source: str
    module: Optional[str] = None
    build_kwargs: Optional[dict] = None
    match: str = "suffix"


def _hf_repo(cls, identifier):
    """``org/repo`` for ``"hf:org/repo"``, and ``None`` for a plain ``"org/repo"``."""
    repo = identifier.removeprefix(_HF_PREFIX)
    if "/" not in repo:
        raise ValueError(
            f"{cls.__name__}.from_weights({identifier!r}): {repo!r} is not a Hugging "
            f"Face repo id. Use 'zeromodels/<name>' for weights in Keras format, or "
            f"'hf:<org>/<repo>' for any other repo, which is converted while it loads."
        )
    return None if repo == identifier else repo


def warn_skipped(skipped):
    """Print a note about weights left at init due to ``skip_mismatch``."""
    if skipped:
        print(
            f"[from_weights] skip_mismatch: left {len(skipped)} weight(s) at their "
            f"initialized values due to shape mismatch (e.g. a resized head): "
            f"{skipped}"
        )


def _url_exists(url):
    """True if a range GET on ``url`` succeeds (uses HF_TOKEN for hf.co if set)."""
    headers = {"User-Agent": "zeromodels", "Range": "bytes=0-0"}
    token = os.environ.get("HF_TOKEN")
    if token and is_huggingface_url(url):
        headers["Authorization"] = f"Bearer {token}"
    try:
        with urllib.request.urlopen(
            urllib.request.Request(url, headers=headers), timeout=30
        ) as response:
            return response.status in (200, 206)
    except Exception:
        return False


def resolve_weights_url(url):
    """Resolve an HF-repo weights URL to a downloadable file URL.

    A weights entry points at an HF repo: a bare repo
    (``https://huggingface.co/<org>/<repo>``) is resolved here to its
    ``model.weights.h5`` (single) or ``model.weights.json`` (sharded); a full
    file / ``resolve`` URL (e.g. ``.../resolve/main/model.weights.h5``) passes
    through unchanged.
    """
    if (
        "/resolve/" in url
        or "/blob/" in url
        or url.endswith((".weights.h5", ".weights.json"))
    ):
        return url
    repo = url.rstrip("/")
    for filename in ("model.weights.h5", "model.weights.json"):
        candidate = f"{repo}/resolve/main/{filename}"
        if _url_exists(candidate):
            return candidate
    raise ValueError(
        f"No 'model.weights.h5' or 'model.weights.json' found in HF repo '{repo}'."
    )


@contextlib.contextmanager
def build_dtype_scope(dtype):
    """Build the model under a global dtype policy (e.g. ``"bfloat16"``).

    A layer's own dtype policy does **not** propagate to sublayers it creates in
    ``__init__``: a nested ``Dense`` / ``Embedding`` reads the *global* policy at
    construction time, so passing ``dtype=`` to a model constructor still leaves
    its weights float32. Setting the global policy here makes the whole model,
    including the lazy build the converter triggers, allocate its variables in
    ``dtype``; a streamed fp32 / bf16 checkpoint is then cast to it on assign, so
    a bf16 model lands at its native ~2 bytes/param instead of an fp32 upcast.
    ``None`` restores the default (fp32) behaviour as a no-op.
    """
    if dtype is None:
        yield
        return
    previous = keras.config.dtype_policy()
    keras.config.set_dtype_policy(dtype)
    try:
        yield
    finally:
        keras.config.set_dtype_policy(previous)


@contextlib.contextmanager
def ready_file_scope(wanted):
    """Whether ``hf:`` weights loaded inside the block use a ready file. See
    :meth:`WeightLoadingMixin.from_weights`."""
    token = _ready_file.set(wanted)
    try:
        yield
    finally:
        _ready_file.reset(token)


@contextlib.contextmanager
def inference_scope():
    """Disable autograd on the torch backend (a no-op on JAX / TensorFlow).

    Weight loading (``build_for_transfer``'s dummy forward, converter transfer)
    and prefill are inference-only, but a torch forward outside this scope builds
    an autograd graph that saves every intermediate for backward. For an MXFP4
    checkpoint that means retaining each layer's ~GB dequantized expert bank, so
    a full-model build at load time can hold tens of GB it never frees and OOM a
    large checkpoint. Wrapping those forwards here keeps them graph-free.
    """
    if keras.backend.backend() == "torch":
        import torch

        with torch.no_grad():
            yield
    else:
        yield


class WeightLoadingMixin:
    """Unified pretrained-weight loading API shared by all zeromodels models.

    Mixed into :class:`BaseModel`. Kept as a plain mixin, **not** a
    ``keras.Model`` subclass, so the model base stays a clean ``keras.Model``
    subclass. Subclasses share a single entry point for loading pretrained
    weights, regardless of source:

    1. **Hub repo (self-describing)**: an ``"org/repo"`` id whose repo carries a
       ``zm_config.json``. The model is rebuilt from that flat config (via
       ``config_class``) and its weights are loaded from the same repo. Works for
       the official weights and for community fine-tunes of the same architecture.
    2. **Hub (``hf:`` conversion)**: an ``"hf:org/repo"`` id pulls the original
       ``config.json`` + safetensors and converts them via ``config_from_hf`` /
       ``transfer_from_hf`` (for repos published in the source library's format).

    A model that ships a typed :class:`~zeromodels.base.BaseConfig` sets
    ``config_class`` (and gets the ``Model(config)`` constructor + ``.config``);
    an ``hf:`` converter additionally provides ``config_from_hf`` and
    ``transfer_from_hf``.

    .. code-block:: python

        class OwlViTDetect(BaseModel):
            config_class = OwlViTConfig

            @classmethod
            def config_from_hf(cls, hf_config: dict): ...

            @classmethod
            def transfer_from_hf(cls, model, state_dict): ...

    Usage:

    .. code-block:: python

        m = OwlViTDetect.from_weights("zeromodels/owlvit-base-patch32")

        m = OwlViTDetect.from_weights("hf:google/owlvit-base-patch32")
        m = OwlViTDetect.from_weights("hf:alice/owlvit-finetune")

        m = OwlViTDetect(OwlViTConfig())  # build from a config, random weights
    """

    HF_MODEL_TYPE = None
    # Typed BaseConfig subclass for this model (set by models that ship one).
    # When present, a repo's flat zm_config.json is parsed through it, the model
    # accepts a config object (``Model(config)``), and exposes ``self.config``.
    config_class = None
    # Default generation settings (e.g. Whisper's suppress_tokens) for models with
    # a ``generate(...)`` method. Written into a repo's zm_config.json under
    # ``generate_args`` and re-attached to the model on repo-id load.
    generate_args = None
    # Default ``load_dtype`` for :meth:`from_weights` when the caller passes none,
    # and the ``dtype`` recorded into a repo's zm_config.json. Defaults to float32
    # (the historical convention for the hosted vision / encoder / ASR weights);
    # models whose hosted weights are bf16 (gemma*, gpt-oss, qwen*, locateanything)
    # override to ``"bfloat16"`` so they load at native ~2 bytes/param instead of an
    # fp32 upcast. Pass ``load_dtype=...`` to override per call.
    default_load_dtype = "float32"

    # This class loads its weights out of a DIFFERENT (bigger) class's hosted checkpoint,
    # instead of reading the repo's weights file directly. Set a :class:`CheckpointSource`:
    #
    #     CHECKPOINT_SOURCE = CheckpointSource("BertMaskedLM", build_kwargs={"add_pooler": True})
    #     CHECKPOINT_SOURCE = CheckpointSource("DebertaV3Model")  # source == cls -> direct load
    #     CHECKPOINT_SOURCE = CheckpointSource(                    # VLM text head
    #         "Qwen3VLConditionalGenerate", module="zeromodels.models.qwen3_vl.qwen3_vl_model",
    #         match="path")
    #
    # ``from_weights`` builds the source, loads the hosted file into it, and copies THIS
    # class's subset out (by counter-stripped suffix for encoders, by full path for VLM text
    # heads). ``None`` = the normal single-class path. See :meth:`_load_from_checkpoint_source`.
    #
    # Two legacy attrs are still recognized and normalized to a CheckpointSource:
    # ``SHARED_CHECKPOINT = (name, build_kwargs)`` (encoder superset) and
    # ``FULL_CHECKPOINT_SOURCES = {declared_full_class: module}`` (VLM text head).
    CHECKPOINT_SOURCE = None
    SHARED_CHECKPOINT = None  # legacy alias for CHECKPOINT_SOURCE (encoder superset)

    @classmethod
    def from_weights(
        cls,
        identifier,
        load_weights=True,
        skip_mismatch=False,
        attn_implementation=None,
        quantization=None,
        load_dtype=None,
        stream=None,
        ready_file=None,
        **kwargs,
    ):
        """Build a model and (optionally) load pretrained weights.

        Args:
            identifier: A Hugging Face repo, in one of two forms:

                * ``"zeromodels/<name>"``: weights in Keras format, loaded as
                  they are by :meth:`from_hub_repo`. Any repo with a
                  ``zm_config.json`` works.
                * ``"hf:<org>/<repo>"``: the original weights, converted while
                  they are read by :meth:`from_hf`. Both transformers-style
                  repos (Llama, CLIP, DETR, …) and timm-style repos
                  (``hf:timm/resnet50.a1_in1k``) work.

            load_weights: If ``False``, only the architecture is built
                (random init). For ``hf:`` ids, ``config.json`` is still
                fetched to size the model; the weight files are not.
            skip_mismatch: If ``True``, weights whose checkpoint shape
                disagrees with the instantiated model are skipped during
                load and left at their default initialization. Useful for
                fine-tuning: pass ``num_classes=N, skip_mismatch=True`` to
                swap in a new classifier head while loading the rest of the
                backbone. Works for both forms of ``identifier``.
            attn_implementation: ``"sdpa"`` (portable manual math, the default
                of most layers), ``"fused"`` (``keras.ops.dot_product_attention``
                with the backend's own kernel selection: torch's flash /
                memory-efficient kernels, XLA on JAX; the SD 3 MMDiT's default)
                or ``"flash"`` (the flash kernel; needs a flash-capable GPU/TPU
                and fp16/bf16). ``None`` leaves every layer at its own default.
                Set before the model is built.
            quantization: ``None`` (default), ``"int8"``, ``"int4"`` or
                ``"fp8"`` (or a :class:`~zeromodels.quantization.\
QuantizationConfig` / scheme). When set, the model is quantized weight-only:
                Dense/Embedding weights become int8 / float8-e4m3 (~4x) or
                block-wise packed int4 (~8x), and the float weights are freed. fp8
                is torch/jax only. The model builds (in ``load_dtype``) then
                quantizes via :func:`zeromodels.quantization.quantize_model`.
            load_dtype: ``None`` resolves, highest priority first, to the repo's
                recorded ``weight_dtype`` (from a zeromodels Hub repo's
                ``zm_config.json`` -- the checkpoint's real precision), then to
                ``cls.default_load_dtype`` (fp32 for most models, bf16 for families
                that ship bf16 weights such as GPT-OSS) for ``hf:`` ids and for
                repos predating ``weight_dtype``. Or pass a dtype string
                such as ``"bfloat16"`` / ``"float16"`` / ``"float32"``. Builds the
                device model under that global dtype policy, so a bf16 checkpoint
                loads at its native ~2 bytes/param instead of being upcast to fp32
                (≈half the device memory, cosine ~0.9998 vs fp32). The streamed
                checkpoint is cast to it on assign. Pass ``"float32"`` to force fp32
                on a bf16 model. Independent of ``quantization``, which runs after
                the build.
            stream: How an ``hf:`` id is read. ``None`` (default)
                downloads the checkpoint to the Hugging Face cache and loads it from
                there, so that the next load needs no download; when the disk has no
                room for it, the weights are streamed. ``True`` always streams them:
                they go from the Hub straight into the model, nothing is written to
                disk, and the next load downloads them again. ``False`` never does.
                Needs a safetensors checkpoint. Weights are converted on the way in
                both cases, a few MB at a time. On PyTorch with a CPU model, weights
                that a downloaded file already holds in ``load_dtype`` are not
                copied: the model uses the file itself, which has to stay on disk.
            ready_file: For ``hf:`` ids on JAX and TensorFlow: whether to keep the
                converted model on disk, in ``$HF_HOME/zeromodels``, and let the model
                use its weights from there. The first load makes the file, which takes
                as much space as the weights of the model; later ones need seconds and
                hardly any memory, because the weights are read when they are first
                used. ``None`` (default) does this for models on the CPU of 100 MB and
                more, if the file takes at most half of the free disk space and the
                weights are not streamed. ``False`` never does, ``True`` always, also
                on a GPU, where the weights are copied out of the file. JAX and
                TensorFlow share the file. Another ``load_dtype`` or another version of
                the checkpoint gets its own.
            **kwargs: Forwarded to the model constructor (or to
                ``from_hf`` when applicable).

        Returns:
            An initialized model instance.
        """
        if (
            attn_implementation is not None
            and attn_implementation not in base_attention.VALID_ATTN_IMPL
        ):
            raise ValueError(
                f"attn_implementation must be one of "
                f"{base_attention.VALID_ATTN_IMPL}, got {attn_implementation!r}"
            )
        resolved_attn = attn_implementation
        if kwargs.pop("cache_converted", False):
            warnings.warn(
                "`cache_converted` has no effect any more: a checkpoint is converted "
                "while it is read, so there is no converted copy to keep. You can "
                "delete ~/.cache/zeromodels/converted.",
                DeprecationWarning,
                stacklevel=2,
            )

        hf_id = _hf_repo(cls, identifier)
        if ready_file and (hf_id is None or keras.backend.backend() == "torch"):
            reason = (
                f"{identifier!r} has weights in Keras format already"
                if hf_id is None
                else "PyTorch uses the checkpoint itself, if `load_dtype` is its dtype"
            )
            warnings.warn(f"`ready_file` has no effect: {reason}.", stacklevel=2)

        if load_dtype is None:
            load_dtype = cls.hub_repo_weight_dtype(identifier)
        if load_dtype is None:
            load_dtype = cls.default_load_dtype

        with (
            base_attention.use_attn_implementation(resolved_attn),
            inference_scope(),
            build_dtype_scope(load_dtype),
            stream_scope(stream),
            ready_file_scope(ready_file),
        ):
            load = cls.from_hub_repo if hf_id is None else cls.from_hf
            model = load(
                hf_id or identifier,
                load_weights=load_weights,
                skip_mismatch=skip_mismatch,
                **kwargs,
            )
        # Quantize here only when nothing already did: a natively-quantized repo (e.g.
        # mxfp4 GPT-OSS) packed itself from its zm_config. Its format is baked into the
        # weights and cannot be re-quantized on load, so a caller asking for a
        # different format is refused rather than silently handed the repo's format.
        if quantization is not None:
            existing = getattr(model, "_quantization_config", None)
            if existing is None:
                from zeromodels.quantization import quantize_model

                model = quantize_model(model, quantization, in_place=True)
            else:
                from zeromodels.quantization.quant_config import resolve_config

                requested = resolve_config(quantization).mode
                current = (
                    existing.get("quant_method")
                    if isinstance(existing, dict)
                    else getattr(existing, "mode", None)
                )
                if current != requested:
                    raise ValueError(
                        f"{cls.__name__}.from_weights({identifier!r}, "
                        f"quantization={quantization!r}) cannot be honored: "
                        f"{identifier!r} ships its own {current!r} quantization baked "
                        f"into its weights, which cannot be re-quantized to "
                        f"{requested!r} during load. Load it without quantization= to "
                        f"keep {current!r}. To build {requested!r} instead, quantize an "
                        f"unquantized build: load a float source (e.g. "
                        f"from_weights('hf:<upstream repo>', quantization={requested!r}), "
                        f"which dequantizes {current!r} first), or dequantize_model() "
                        f"this model and quantize_model(..., {requested!r})."
                    )

        model._attn_implementation = resolved_attn
        return model

    @staticmethod
    def _load_converted(
        build, convert, hf_id, skip_mismatch=False, token=None, revision=None
    ):
        """``build()`` with the weights of a source-format Hub repo.

        ``convert(model, state_dict)`` is ``transfer_from_hf`` or
        ``transfer_from_timm``. It runs once, on arrays that have a shape but no data;
        the bytes are then read straight to the place it gave them. See
        :mod:`zeromodels.conversion.zeroload`.
        """
        checkpoint = open_hf_checkpoint(hf_id, token=token, revision=revision)
        if _ready_file.get() and not isinstance(checkpoint, Checkpoint):
            warnings.warn(
                "`ready_file` has no effect: it needs a safetensors checkpoint.",
                stacklevel=4,
            )
        with skip_mismatched_weights(skip_mismatch) as skipped:
            model = build_and_load(build, convert, checkpoint, ready=_ready_file.get())
        warn_skipped(skipped)
        return model

    @classmethod
    def transfer_from_timm(cls, keras_model, state_dict):
        """Map a timm state-dict onto ``keras_model``'s weights.

        Default raises :class:`NotImplementedError`. Subclasses opt in
        by implementing the per-family timm-name → keras-weight mapping
        (typically delegating to a module-level
        ``transfer_<family>_weights`` function). Reached via
        :meth:`from_hf` when ``HF_MODEL_TYPE is None`` (i.e., the
        family loads from timm-style repos, not transformers-style
        ones).
        """
        raise NotImplementedError(
            f"{cls.__name__} does not support loading from timm-style HF "
            f"repos. Implement `transfer_from_timm` to enable it."
        )

    @staticmethod
    def load_weights_from_url(model, url, skip_mismatch=False):
        """Download release weights into an (already built) ``model``.

        Handles a single ``.weights.h5`` or a sharded ``.weights.json`` index
        (downloads each shard listed in ``weight_map`` from the same release),
        and a bare HF-repo URL (``https://huggingface.co/<org>/<repo>``), which is
        resolved to the repo's ``model.weights.h5`` / ``model.weights.json``.

        The download is delegated to :func:`~zeromodels.conversion.\
download_weights`: a Hugging Face repo is fetched through the HF cache
        (concurrent shards, resume, Xet, reuse across runs); any other URL
        streams directly.
        """
        url = resolve_weights_url(url)
        model.load_weights(download_weights(url), skip_mismatch=skip_mismatch)

    @classmethod
    def timm_model_configs(cls):
        import importlib
        import pkgutil

        pkg_name = cls.__module__.rsplit(".", 1)[0]
        try:
            pkg = importlib.import_module(pkg_name)
        except Exception:
            return None
        for info in pkgutil.iter_modules(getattr(pkg, "__path__", [])):
            if info.name.startswith("convert_") and info.name.endswith(
                "_timm_to_keras"
            ):
                try:
                    conv = importlib.import_module(f"{pkg_name}.{info.name}")
                except Exception:
                    continue
                for attr in sorted(dir(conv)):
                    if attr.endswith("_MODEL_CONFIG") and isinstance(
                        getattr(conv, attr), dict
                    ):
                        return getattr(conv, attr)
        return None

    @classmethod
    def _timm_config(cls, hf_id, variant=None):
        """Constructor arguments for a timm repo, which has no config to read them from.

        They come from the converter's table. ``variant`` is a key of it, and is
        inferred from the repo's name when it is not given.
        """
        configs = cls.timm_model_configs() or {}
        if variant is None:
            stem = hf_id.split("/")[-1].replace(".", "_")
            matches = [
                candidate
                for candidate in configs
                if stem == candidate or stem.startswith(candidate + "_")
            ]
            # The longest name is the most specific: vgg11_bn over vgg11.
            variant = max(matches, key=len, default=None)
        if variant not in configs:
            problem = (
                f"Unknown variant {variant!r}."
                if variant
                else f"Cannot infer the variant from {hf_id!r}. Pass `variant=`."
            )
            raise ValueError(
                f"{cls.__name__}: {problem} Available variants: {sorted(configs)}"
            )
        return dict(configs[variant])

    @classmethod
    def _accepts_hub_class(cls, declared):
        """Whether a repo whose ``zm_config.json`` declares model_class
        ``declared`` may be loaded by this class.

        Default: only the exact same class (strict). A family whose several task
        heads share one weights repo (CLIP / SigLIP: the full model plus its
        zero-shot / classify / embed / vision / text heads) sets
        :attr:`HUB_REPO_SIBLINGS` to the set of sibling class names, so any of
        them can load the repo whose config names the canonical full model.
        """
        return declared in getattr(cls, "HUB_REPO_SIBLINGS", frozenset())

    @classmethod
    def _config_from_zm_spec(cls, spec, variant):
        """Constructor kwargs from a parsed ``zm_config.json``. No model_class guard,
        no weight loading."""
        from zeromodels.conversion.zm_config import ZM_METADATA_KEYS, retuple

        if spec is not None and isinstance(spec.get("config"), dict):
            # legacy nested format: constructor kwargs under a "config" *dict* key.
            # (Guard on dict: some models, e.g. MobileNet, have a flat field literally
            # named "config" whose value is an arch string, not the legacy wrapper.)
            return retuple(spec["config"])
        if spec is not None:
            # flat format: hyperparameters at the top level (transformers style).
            fields = {k: v for k, v in spec.items() if k not in ZM_METADATA_KEYS}
            if cls.config_class is not None:
                # A typed config silently drops keys it does not annotate, so a
                # behavior-changing field a newer repo adds (e.g. rope_scaling_factor)
                # would be ignored and the model built wrong with no signal. Surface
                # it instead, matching the untyped branch below (which raises on an
                # unaccepted constructor kwarg).
                unknown = cls.config_class.unknown_keys(fields)
                if unknown:
                    raise ValueError(
                        f"{cls.__name__}.from_weights: '{variant}' zm_config.json has "
                        f"config key(s) {sorted(unknown)} that this zeromodels "
                        f"version does not recognize. The repo is likely newer than "
                        f"the installed zeromodels: upgrade it (ignoring these could "
                        f"change the model, e.g. context length or rope scaling), or "
                        f"remove the key(s) if you are hand-editing the config."
                    )
                return cls.config_class.from_dict(fields).constructor_kwargs()
            fields.pop("model_type", None)
            return retuple(fields)
        raise ValueError(
            f"Cannot load '{variant}': the repo has no zm_config.json. If it holds the "
            f"original weights, load it with the 'hf:' prefix: "
            f"{cls.__name__}.from_weights('hf:<org>/<repo>')."
        )

    @staticmethod
    def _apply_generate_args(model, spec):
        """Attach a repo's zm_config ``generate_args`` to the built model, so its
        ``generate(...)`` picks up the repo's default generation settings. Merged
        over the class default, so a repo that overrides only some keys keeps the
        rest."""
        if spec is not None and spec.get("generate_args"):
            merged = dict(getattr(type(model), "generate_args", None) or {})
            merged.update(spec["generate_args"])
            model.generate_args = merged

    @staticmethod
    def _apply_quantization_config(model, quantization_config):
        """Run the matching :class:`ZmQuantizer` so a natively-quantized repo (e.g.
        an mxfp4 GPT-OSS checkpoint) swaps in its packed layers *before* the weights
        load, and stamps ``model._quantization_config`` for save round-trips. The
        model stays quantization-agnostic; this is the sole thing that packs it.

        Returns the prepared model, which the caller must use in place of ``model``.
        No-op (returns ``model`` unchanged)
        when the repo carries no ``quantization_config`` block."""
        if quantization_config:
            from zeromodels.quantization import get_zm_quantizer

            model = get_zm_quantizer(quantization_config).preprocess_model(model)
        return model

    @staticmethod
    def hub_repo_weight_dtype(identifier):
        """The dtype a Hub repo's weights are stored in, or ``None``.

        Reads ``weight_dtype`` from the repo's ``zm_config.json`` (written by
        :func:`~zeromodels.conversion.zm_config.write_zm_config`) so
        :meth:`from_weights` can build at the checkpoint's real precision. Returns
        ``None`` for an ``hf:`` id (whose precision comes from the class default),
        for repos written before ``weight_dtype`` existed, and when the lookup
        fails -- so an offline or private repo falls back rather than raising.
        """
        if identifier.startswith(_HF_PREFIX) or "/" not in identifier:
            return None
        from zeromodels.conversion.zm_config import load_zm_config

        try:
            spec = load_zm_config(identifier.rstrip("/"))
        except Exception:
            return None
        return (spec or {}).get("weight_dtype")

    @classmethod
    def build_from_hub_repo(cls, repo_id, **kwargs):
        """Build (unloaded) from a repo's ``zm_config.json``, bypassing the
        model_class guard. For task heads that share a family's weights repo and
        load by copying from the full model rather than reading the h5 directly."""
        from zeromodels.conversion.zm_config import load_zm_config

        repo_id = repo_id.rstrip("/")
        variant = repo_id.rsplit("/", 1)[-1]
        spec = load_zm_config(repo_id)
        config = cls._config_from_zm_spec(spec, variant)
        config.update(kwargs)
        model = cls(**config)
        cls._apply_generate_args(model, spec)
        model = cls._apply_quantization_config(
            model, spec.get("quantization_config") if spec else None
        )
        return model

    @classmethod
    def _normalized_checkpoint_source(cls, declared):
        """Resolve this class's checkpoint source to a :class:`CheckpointSource`, or ``None``.

        Prefers the ``CHECKPOINT_SOURCE`` attr; falls back to the legacy ``SHARED_CHECKPOINT``
        (encoder superset) and ``FULL_CHECKPOINT_SOURCES`` (VLM full model, keyed by the repo's
        declared ``model_class``) spellings, so old declarations keep working.
        """
        cs = getattr(cls, "CHECKPOINT_SOURCE", None)
        if cs is not None:
            return cs
        shared = getattr(cls, "SHARED_CHECKPOINT", None)
        if shared is not None:
            name, build_kwargs = shared
            return CheckpointSource(name, None, build_kwargs, "suffix")
        full = getattr(cls, "FULL_CHECKPOINT_SOURCES", None) or {}
        if declared in full:
            return CheckpointSource(declared, full[declared], None, "path")
        return None

    @classmethod
    def _checkpoint_source_for(cls, declared, match):
        """The :class:`CheckpointSource` to apply for this load, or ``None``.

        ``match`` selects the family so the dispatch keeps its ordering: a ``"path"`` (VLM)
        source is resolved BEFORE the sibling guard and fires only when the repo's zm_config
        declares the full source class (and it is not this class); a ``"suffix"`` (encoder)
        source is resolved AFTER the guard and is unconditional.
        """
        cs = cls._normalized_checkpoint_source(declared)
        if cs is None or cs.match != match:
            return None
        if cs.match == "path" and (declared != cs.source or declared == cls.__name__):
            return None
        return cs

    @classmethod
    def _load_from_checkpoint_source(
        cls, repo_id, cs, load_weights=True, skip_mismatch=False, **kwargs
    ):
        """Load THIS class out of a bigger sibling's hosted checkpoint (see
        :class:`CheckpointSource`).

        ``match="path"``: build the full model and copy this head's backbone out of it (a VLM
        text head reading a multimodal checkpoint; the vision / audio weights go unused).

        ``match="suffix"``: the family ships one SUPERSET file (encoder + masked-LM + task
        heads). Keras' ``.weights.h5`` maps weights by structural index, so a direct
        cross-class load misplaces them; instead the superset is loaded into a reference of
        its OWN class (an exact structural match) and this class's weights are copied out by
        counter-stripped path suffix. When this class *is* the superset and builds identically
        (no reference kwargs), the file loads directly.
        """
        if cs.match == "path":
            full_cls = getattr(importlib.import_module(cs.module), cs.source)
            return cls._load_backbone_from_full(
                full_cls,
                repo_id,
                load_weights=load_weights,
                skip_mismatch=skip_mismatch,
                **kwargs,
            )

        from zeromodels.conversion import copy_weights_by_path_suffix

        model = cls.build_from_hub_repo(repo_id, **kwargs)
        if not load_weights:
            return model
        if hasattr(model, "build_for_transfer") and not model.built:
            model.build_for_transfer()

        url = f"https://huggingface.co/{repo_id}"
        ref_name = cs.source
        ref_kwargs = cs.build_kwargs or {}
        if cls.__name__ == ref_name and not ref_kwargs:
            cls.load_weights_from_url(model, url, skip_mismatch)
            return model

        ref_module = (
            importlib.import_module(cs.module)
            if cs.module
            else sys.modules[cls.__module__]
        )
        ref_cls = getattr(ref_module, ref_name)
        ref = ref_cls.build_from_hub_repo(repo_id, **ref_kwargs)
        if hasattr(ref, "build_for_transfer") and not ref.built:
            ref.build_for_transfer()
        ref_cls.load_weights_from_url(ref, url, skip_mismatch)
        skipped = copy_weights_by_path_suffix(ref, model)
        del ref
        if skipped:
            warnings.warn(
                f"{cls.__name__}: [{', '.join(skipped)}] left randomly initialized "
                f"(the checkpoint has no weights for them). Fine-tune before use.",
                stacklevel=2,
            )
        return model

    @classmethod
    def from_hub_repo(cls, repo_id, load_weights=True, skip_mismatch=False, **kwargs):
        """Build + load a model from a Hub repo id carrying ``zm_config.json``.

        The repo describes itself: ``zm_config.json`` names the class and the
        constructor kwargs, and the weights live in the same repo
        (``model.weights.h5`` / sharded ``model.weights.json``). This is the
        loading path for ``from_weights("org/repo")``: nothing about the variant
        is hardcoded in the package, so community fine-tunes of the same
        architecture load the same way as the official weights.
        """
        from zeromodels.conversion.zm_config import load_zm_config

        repo_id = repo_id.rstrip("/")
        variant = repo_id.rsplit("/", 1)[-1]
        spec = load_zm_config(repo_id)
        declared = spec.get("model_class") if spec is not None else None
        if spec is not None:
            # A head can load its backbone out of a fuller (e.g. multimodal) sibling
            # checkpoint whose zm_config declares that full class: build it and copy this
            # head's weights out, dropping the rest (a text head reading a VLM checkpoint).
            # Checked before the sibling guard, since the head does not "accept" that class.
            cs = cls._checkpoint_source_for(declared, "path")
            if cs is not None:
                return cls._load_from_checkpoint_source(
                    repo_id,
                    cs,
                    load_weights=load_weights,
                    skip_mismatch=skip_mismatch,
                    **kwargs,
                )
            if (
                declared
                and declared != cls.__name__
                and not cls._accepts_hub_class(declared)
            ):
                raise ValueError(
                    f"'{repo_id}' zm_config.json declares model_class "
                    f"'{declared}', but {cls.__name__}.from_weights() was called. "
                    f"Load it with {declared}.from_weights('{repo_id}')."
                )

        # A family sharing one superset checkpoint (encoder + masked-LM + task heads) loads
        # this class's weights out of that checkpoint by path suffix -- so the whole family is
        # one hosted file. (Runs after the sibling guard above so cross-family loads raise.)
        cs = cls._checkpoint_source_for(declared, "suffix")
        if cs is not None:
            return cls._load_from_checkpoint_source(
                repo_id,
                cs,
                load_weights=load_weights,
                skip_mismatch=skip_mismatch,
                **kwargs,
            )

        config = cls._config_from_zm_spec(spec, variant)
        config.update(kwargs)
        model = cls(**config)
        cls._apply_generate_args(model, spec)
        # Swap in packed layers BEFORE building, so the packed weights load into them.
        model = cls._apply_quantization_config(
            model, spec.get("quantization_config") if spec else None
        )

        if load_weights:
            if hasattr(model, "build_for_transfer") and not model.built:
                model.build_for_transfer()
            cls.load_weights_from_url(
                model, f"https://huggingface.co/{repo_id}", skip_mismatch
            )
        return model

    @classmethod
    def from_hf(
        cls,
        hf_id,
        load_weights=True,
        variant=None,
        skip_mismatch=False,
        **kwargs,
    ):
        """Load a model from a model-hub repo.

        Two flavours, auto-detected by :attr:`HF_MODEL_TYPE`:

        1. **Transformers-style repos** (``HF_MODEL_TYPE`` set: CLIP,
           SigLIP, DETR, EoMT, …): pulls ``config.json``, validates
           ``model_type``, builds via :meth:`config_from_hf`, and
           dispatches to :meth:`transfer_from_hf`.
        2. **Timm-style repos** (``HF_MODEL_TYPE is None``: ResNet,
           ConvNeXt, EfficientNet, …): infers the zeromodels
           variant from the repo's trailing path segment, builds via
           :meth:`timm_model_configs`, and dispatches to
           :meth:`transfer_from_timm`. No ``config.json`` is parsed
           (timm checkpoints don't carry a transformers-style
           ``model_type``).

        Args:
            hf_id: Model-hub id, e.g.
                ``"openai/clip-vit-base-patch16"`` (transformers-style)
                or ``"timm/resnet50.a1_in1k"`` (timm-style).
            load_weights: If ``False``, only the architecture is built.
            variant: For timm-style repos, override the inferred
                zeromodels variant id (e.g., for community fine-tunes
                whose repo name doesn't follow the timm convention).
                Ignored for transformers-style repos.
            **kwargs: Forwarded to the model constructor.

        Returns:
            An initialized model instance.
        """
        if cls.HF_MODEL_TYPE is None:
            config = cls._timm_config(hf_id, variant) | kwargs
            if not load_weights:
                return cls(**config)
            return cls._load_converted(
                lambda: cls(**config), cls.transfer_from_timm, hf_id, skip_mismatch
            )

        config_path = hf_hub_download(hf_id, "config.json")
        with open(config_path, "r") as f:
            hf_config = flat_rope_config(json.load(f))
        cls.assert_hf_model_type(hf_id, hf_config)
        zeromodels_kwargs = cls.config_from_hf(hf_config)
        zeromodels_kwargs.update(kwargs)
        if not load_weights:
            return cls(**zeromodels_kwargs)
        return cls._load_converted(
            lambda: cls(**zeromodels_kwargs),
            cls.transfer_from_hf,
            hf_id,
            skip_mismatch,
            # The weights must be of the commit that the config describes.
            revision=snapshot_commit(config_path),
        )

    @classmethod
    def assert_hf_model_type(cls, hf_id, hf_config):
        """Reject configs whose ``model_type`` doesn't match this class.

        Fails fast with a clear message instead of letting the user wait
        for a ``KeyError`` or shape mismatch deep inside weight transfer.
        Subclasses opt in by setting ``cls.HF_MODEL_TYPE``; the check is
        skipped when it's ``None``.
        """
        expected = cls.HF_MODEL_TYPE
        if expected is None:
            return
        if isinstance(expected, str):
            expected = (expected,)
        actual = hf_config.get("model_type")
        if actual not in expected:
            options = expected[0] if len(expected) == 1 else f"one of {list(expected)}"
            raise ValueError(
                f"{cls.__name__} can only load HF models whose "
                f"config.json model_type is {options}, but '{hf_id}' "
                f"has model_type={actual!r}. This zeromodels class is the "
                f"wrong destination for that checkpoint."
            )

    @classmethod
    def config_from_hf(cls, hf_config):
        """Map a ``config.json`` dict to ``cls.__init__`` kwargs.

        ``hf_config`` is the result of ``json.load(open("config.json"))``
        a plain dict, not a ``transformers`` config object. Subclasses
        must override this to support ``"hf:"`` loading.
        """
        raise NotImplementedError(f"{cls.__name__}.config_from_hf is not implemented.")

    @classmethod
    def transfer_from_hf(cls, keras_model, hf_state_dict):
        """Transfer weights from a source ``state_dict`` into ``keras_model``.

        ``hf_state_dict`` is a flat ``{name: numpy_array}`` mapping.
        Subclasses must override this to support ``"hf:"`` loading.
        """
        raise NotImplementedError(
            f"{cls.__name__}.transfer_from_hf is not implemented."
        )


class PreprocessorMixin(keras.layers.Layer):
    """Single base for every zeromodels preprocessing layer: tokenizers,
    processors, image processors, and feature extractors all inherit it.

    Preprocessing layers are stateless utility layers (no weights to build) that
    take *Python* inputs (strings, chat-message lists, raw images, raw audio)
    not tensors. ``__call__`` forwards straight to ``call`` so those inputs can be
    passed positionally (Keras's ``Layer.__call__`` rejects non-tensor positional
    args).

    The loading API, ``from_weights`` / ``from_hub_repo`` / ``from_hf``, mirrors
    the model-side :class:`WeightLoadingMixin`, so a preprocessor loads with the
    *same* identifier as its model, a ``"zeromodels/<name>"`` repo or an
    ``"hf:org/repo"`` id::

        gen = Qwen2TextGenerate.from_weights("zeromodels/qwen2-7b-instruct")
        tok = Qwen2Tokenizer.from_weights("zeromodels/qwen2-7b-instruct")
        tok = CLIPTokenizer.from_weights("hf:openai/clip-vit-base-patch16")

    Subclasses (:class:`BaseTokenizer`, :class:`BaseProcessor`,
    :class:`BaseImageProcessor`, :class:`BaseAudioFeatureExtractor`) implement
    ``call``; the base bakes in no defaults but provides a generic
    ``get_config`` / ``from_config`` (below) so a Keras save/reload round-trips
    the constructor state without every subclass hand-writing one.
    """

    def get_config(self):
        """Serialize the constructor state so a Keras save/reload round-trips.

        Keras's default ``Layer.get_config`` returns only ``{name, trainable,
        dtype}`` and would silently drop every real argument (e.g. a CLIP
        processor's ``image_resolution``), so read the values straight off the
        instance by walking the constructor signature: each named parameter maps
        to a same-named attribute (``self.image_resolution``, ``self.size``, ...),
        falling back to the parameter default; ``self`` and ``*args`` /
        ``**kwargs`` are skipped. A subclass with unusual state (e.g.
        :class:`BaseProcessor`, whose sub-components are Keras objects) still
        overrides this.
        """
        from zeromodels.conversion.zm_config import _jsonable

        config = {}
        for name, param in inspect.signature(type(self).__init__).parameters.items():
            if name == "self" or param.kind in (
                param.VAR_POSITIONAL,
                param.VAR_KEYWORD,
            ):
                continue
            # A processor may transform its argument (e.g. a mean tuple into a
            # tensor); _jsonable turns that back into a serializable form the
            # constructor re-accepts (tensor -> list, numpy -> python).
            if hasattr(self, name):
                config[name] = _jsonable(getattr(self, name))
            elif param.default is not inspect.Parameter.empty:
                config[name] = _jsonable(param.default)
        return config

    @classmethod
    def from_config(cls, config):
        return cls(**config)

    @classmethod
    def from_weights(cls, identifier, **kwargs):
        repo = _hf_repo(cls, identifier)
        if repo is None:
            return cls.from_hub_repo(identifier, **kwargs)
        return cls.from_hf(repo, **kwargs)

    @classmethod
    def from_hub_repo(cls, repo_id, **kwargs):
        """Build the preprocessor from a repo's ``zm_preprocessor.json``.

        Mirrors the model's :meth:`WeightLoadingMixin.from_hub_repo`, so a
        processor loads with the same repo id as its model
        (``DETRImageProcessor.from_weights("zeromodels/detr-resnet-50")``).
        Transformers-style: a repo that carries no ``zm_preprocessor.json`` raises,
        rather than silently returning generic defaults; build the defaults
        explicitly with ``cls()`` if that is what you want.
        """
        from zeromodels.conversion.zm_config import (
            ZM_METADATA_KEYS,
            load_zm_preprocessor,
        )

        spec = load_zm_preprocessor(repo_id.rstrip("/"))
        if spec is None:
            raise OSError(
                f"{repo_id} does not appear to have a file named "
                f"zm_preprocessor.json. Build {cls.__name__} with default settings "
                f"via {cls.__name__}() instead, or add a zm_preprocessor.json to "
                f"the repo."
            )
        if "config" in spec:
            config = dict(spec["config"])  # legacy nested format
        else:
            config = {k: v for k, v in spec.items() if k not in ZM_METADATA_KEYS}
        config.update(kwargs)
        return cls(**config)

    @classmethod
    def from_hf(cls, repo, **kwargs):
        if "hf_id" not in inspect.signature(cls).parameters:
            raise NotImplementedError(
                f"{cls.__name__} cannot load from an 'hf:' repo: its constructor "
                f"takes no `hf_id`. Load it from a 'zeromodels/<name>' repo, or "
                f"override `from_hf` to fetch the files from {repo!r}."
            )
        return cls(hf_id=repo, **kwargs)

    def __call__(self, *args, **kwargs):
        return self.call(*args, **kwargs)

    def call(self, *args, **kwargs):
        raise NotImplementedError(f"{type(self).__name__} must implement `call`.")
