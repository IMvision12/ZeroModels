"""Sentence Transformer text embedding models (Keras 3)."""

from __future__ import annotations

import json
import os
import re

import keras
from keras import layers, ops

from zeromodels.base import BaseModel
from zeromodels.base.base_mixin import inference_scope, warn_skipped
from zeromodels.conversion.hf_download_utils import download_hf_state_dict
from zeromodels.conversion.weight_transfer_util import skip_mismatched_weights

from .sentence_transformer_backbones import SENTENCE_TRANSFORMER_BACKBONES, get_backbone
from .sentence_transformer_config import SentenceTransformerConfig
from .sentence_transformer_layers import (
    SentenceTransformerNormalize,
    SentenceTransformerPooling,
)

# ``modules.json`` types, as written before and since sentence-transformers 5.4.
MODULE_TYPES = {
    "sentence_transformers.models.Transformer": "Transformer",
    "sentence_transformers.models.Pooling": "Pooling",
    "sentence_transformers.models.Dense": "Dense",
    "sentence_transformers.models.Normalize": "Normalize",
    "sentence_transformers.base.modules.transformer.Transformer": "Transformer",
    "sentence_transformers.sentence_transformer.modules.pooling.Pooling": "Pooling",
    "sentence_transformers.base.modules.dense.Dense": "Dense",
    "sentence_transformers.base.modules.normalize.Normalize": "Normalize",
}

# Class names hosted zm_config.json files declared before ZMSentenceTransformer; their
# repos load unchanged.
SENTENCE_TRANSFORMER_HUB_SIBLINGS = frozenset(
    {
        "ZMSentenceTransformer",
        "SentenceTransformerModel",
        "SentenceTransformer",
        "SentenceTransformerTextEmbed",
    }
)


@keras.saving.register_keras_serializable(package="zeromodels")
@keras.saving.register_keras_serializable(
    package="zeromodels", name="SentenceTransformerModel"
)
@keras.saving.register_keras_serializable(
    package="zeromodels", name="SentenceTransformerTextEmbed"
)
class ZMSentenceTransformer(BaseModel):
    """Sentence embedding model: encoder + pooling (+ optional Dense) + normalize.

    Matches popular Sentence-Transformers stacks such as
    ``sentence-transformers/all-mpnet-base-v2`` (MPNet encoder, mean pooling,
    L2 normalize). Load an upstream checkpoint with::

        model = ZMSentenceTransformer.from_weights(
            "hf:sentence-transformers/all-mpnet-base-v2"
        )
        tok = ZMSentenceTransformerTokenizer.from_weights(
            "hf:sentence-transformers/all-mpnet-base-v2",
            revision=model.source_revision,
        )
        emb = model(tok(["a cat", "a dog"]))["embeddings"]

    Or the ST-style helper::

        emb = model.encode(["a cat", "a dog"], tokenizer=tok)

    Args:
        backbone_type: Encoder family (MPNet, BERT, RoBERTa, XLM-R, DistilBERT, ALBERT,
            Gemma 3, EmbeddingGemma 2 text).
        pooling: ``\"mean\"`` | ``\"cls\"`` | ``\"max\"``.
        normalize_embeddings: If True, L2-normalize the output vectors.
        projection_dim: Optional Dense width after pooling (None = identity).
        projection_hidden_dim: Width of an extra linear Dense placed before the
            ``projection_dim`` one (EmbeddingGemma's two-layer projection).
        projection_use_bias: Whether the Dense projections carry a bias.
        max_seq_len: Default tokenizer truncation length (stored in config).
        Other kwargs: forwarded to the backbone (``vocab_size``, ``embed_dim``, …).
    """

    config_class = SentenceTransformerConfig
    # Accept zeromodels ``sentence_transformer`` configs and upstream ST hubs
    # whose root ``config.json`` is the backbone transformers config
    # (``model_type: mpnet`` for all-mpnet-base-v2). Pooling / normalize come
    # from sibling ST files read in :meth:`from_hf`.
    HF_MODEL_TYPE = ("sentence_transformer", *SENTENCE_TRANSFORMER_BACKBONES)
    HUB_REPO_SIBLINGS = SENTENCE_TRANSFORMER_HUB_SIBLINGS

    def __init__(
        self,
        backbone_type="mpnet",
        vocab_size=30527,
        embed_dim=768,
        num_layers=12,
        num_heads=12,
        mlp_dim=3072,
        max_position_embeddings=514,
        relative_attention_num_buckets=32,
        hidden_act="gelu",
        layer_norm_eps=1e-5,
        pad_token_id=1,
        type_vocab_size=2,
        embedding_size=None,
        num_hidden_groups=1,
        inner_group_num=1,
        num_kv_heads=None,
        head_dim=None,
        query_pre_attn_scalar=256.0,
        sliding_window=512,
        sliding_window_pattern=6,
        rope_theta=1000000.0,
        rope_local_theta=10000.0,
        num_global_kv_heads=None,
        global_head_dim=None,
        hidden_size_per_layer_input=None,
        embedding_dim=None,
        layer_types=None,
        dropout=0.0,
        attention_dropout=0.0,
        pooling="mean",
        normalize_embeddings=True,
        projection_hidden_dim=None,
        projection_dim=None,
        projection_use_bias=True,
        projection_activation="linear",
        similarity_fn_name="cosine",
        max_seq_len=384,
        name="ZMSentenceTransformer",
        **kwargs,
    ):
        for k in ("model", "hf_id", "url", "num_classes"):
            kwargs.pop(k, None)

        backbone = get_backbone(backbone_type)
        if pooling not in ("mean", "cls", "max"):
            raise ValueError(f"pooling must be mean|cls|max, got {pooling!r}")
        if projection_activation not in ("linear", "tanh"):
            raise ValueError(
                f"Unsupported projection activation: {projection_activation!r}"
            )
        if projection_hidden_dim is not None and projection_dim is None:
            raise ValueError("projection_hidden_dim requires projection_dim")
        if similarity_fn_name not in ("cosine", "dot"):
            raise ValueError(f"Unsupported similarity function: {similarity_fn_name!r}")

        config = SentenceTransformerConfig(
            backbone_type=backbone_type,
            vocab_size=vocab_size,
            embed_dim=embed_dim,
            num_layers=num_layers,
            num_heads=num_heads,
            mlp_dim=mlp_dim,
            max_position_embeddings=max_position_embeddings,
            relative_attention_num_buckets=relative_attention_num_buckets,
            hidden_act=hidden_act,
            layer_norm_eps=layer_norm_eps,
            pad_token_id=pad_token_id,
            type_vocab_size=type_vocab_size,
            embedding_size=embedding_size,
            num_hidden_groups=num_hidden_groups,
            inner_group_num=inner_group_num,
            num_kv_heads=num_kv_heads,
            head_dim=head_dim,
            query_pre_attn_scalar=query_pre_attn_scalar,
            sliding_window=sliding_window,
            sliding_window_pattern=sliding_window_pattern,
            rope_theta=rope_theta,
            rope_local_theta=rope_local_theta,
            num_global_kv_heads=num_global_kv_heads,
            global_head_dim=global_head_dim,
            hidden_size_per_layer_input=hidden_size_per_layer_input,
            embedding_dim=embedding_dim,
            layer_types=layer_types,
            dropout=dropout,
            attention_dropout=attention_dropout,
            pooling=pooling,
            normalize_embeddings=normalize_embeddings,
            projection_hidden_dim=projection_hidden_dim,
            projection_dim=projection_dim,
            projection_use_bias=projection_use_bias,
            projection_activation=projection_activation,
            similarity_fn_name=similarity_fn_name,
            max_seq_len=max_seq_len,
        )

        inputs = {
            "input_ids": layers.Input(shape=(None,), dtype="int32", name="input_ids"),
            "attention_mask": layers.Input(
                shape=(None,), dtype="int32", name="attention_mask"
            ),
        }
        if backbone.token_type_ids:
            inputs["token_type_ids"] = layers.Input(
                shape=(None,), dtype="int32", name="token_type_ids"
            )
        sequence_output = backbone.build(inputs, config)

        pooled = SentenceTransformerPooling(pooling=pooling, name="pooling")(
            [sequence_output, inputs["attention_mask"]]
        )

        if projection_hidden_dim is not None:
            pooled = layers.Dense(
                int(projection_hidden_dim),
                use_bias=projection_use_bias,
                name="projection_hidden",
            )(pooled)
        if projection_dim is not None:
            pooled = layers.Dense(
                int(projection_dim),
                activation=projection_activation,
                use_bias=projection_use_bias,
                name="projection",
            )(pooled)
            out_dim = int(projection_dim)
        else:
            out_dim = int(sequence_output.shape[-1])

        if normalize_embeddings:
            embeddings = SentenceTransformerNormalize(name="normalize")(pooled)
        else:
            embeddings = pooled

        super().__init__(
            inputs=inputs,
            outputs={
                "embeddings": embeddings,
                "token_embeddings": sequence_output,
            },
            name=name,
            **kwargs,
        )
        self.backbone_type = backbone_type
        self.vocab_size = vocab_size
        self.embed_dim = embed_dim
        self.num_layers = num_layers
        self.num_heads = num_heads
        self.mlp_dim = mlp_dim
        self.max_position_embeddings = max_position_embeddings
        self.relative_attention_num_buckets = relative_attention_num_buckets
        self.hidden_act = hidden_act
        self.layer_norm_eps = layer_norm_eps
        self.pad_token_id = pad_token_id
        self.type_vocab_size = type_vocab_size
        self.embedding_size = embedding_size
        self.num_hidden_groups = num_hidden_groups
        self.inner_group_num = inner_group_num
        self.num_kv_heads = num_kv_heads
        self.head_dim = head_dim
        self.query_pre_attn_scalar = query_pre_attn_scalar
        self.sliding_window = sliding_window
        self.sliding_window_pattern = sliding_window_pattern
        self.rope_theta = rope_theta
        self.rope_local_theta = rope_local_theta
        self.num_global_kv_heads = num_global_kv_heads
        self.global_head_dim = global_head_dim
        self.hidden_size_per_layer_input = hidden_size_per_layer_input
        self.embedding_dim = embedding_dim
        self.layer_types = layer_types
        self.dropout = dropout
        self.attention_dropout = attention_dropout
        self.pooling = pooling
        self.normalize_embeddings = normalize_embeddings
        self.projection_hidden_dim = projection_hidden_dim
        self.projection_dim = projection_dim
        self.projection_use_bias = projection_use_bias
        self.projection_activation = projection_activation
        self.similarity_fn_name = similarity_fn_name
        self.max_seq_len = max_seq_len
        self.output_embedding_dim = out_dim
        self.config = config

        if backbone.needs_forward:
            with inference_scope():
                dummy = ops.ones((1, 2), dtype="int32")
                self(dict.fromkeys(inputs, dummy))

    @classmethod
    def config_from_hf(cls, hf_config):
        """Map a transformers backbone ``config.json`` to constructor kwargs.

        Pooling / normalize / max_seq_len are filled by :meth:`from_hf` from the
        Sentence-Transformers sidecar files when present.
        """
        kind = hf_config["model_type"]
        if kind == "distilbert":
            return {
                "backbone_type": kind,
                "vocab_size": hf_config["vocab_size"],
                "embed_dim": hf_config["dim"],
                "num_layers": hf_config["n_layers"],
                "num_heads": hf_config["n_heads"],
                "mlp_dim": hf_config["hidden_dim"],
                "max_position_embeddings": hf_config["max_position_embeddings"],
                "hidden_act": hf_config.get("activation", "gelu"),
                "layer_norm_eps": 1e-12,
                "pad_token_id": hf_config.get("pad_token_id", 0),
            }
        if kind == "gemma3_text":
            return cls._gemma3_config_from_hf(hf_config)
        if kind in ("embedding_gemma2", "embedding_gemma2_text"):
            return cls._embedding_gemma2_config_from_hf(hf_config)
        result = {
            "backbone_type": kind,
            "vocab_size": hf_config["vocab_size"],
            "embed_dim": hf_config["hidden_size"],
            "num_layers": hf_config["num_hidden_layers"],
            "num_heads": hf_config["num_attention_heads"],
            "mlp_dim": hf_config["intermediate_size"],
            "max_position_embeddings": hf_config["max_position_embeddings"],
            "hidden_act": hf_config.get("hidden_act", "gelu"),
            "layer_norm_eps": hf_config.get("layer_norm_eps", 1e-5),
            "pad_token_id": hf_config.get("pad_token_id", 1),
            "type_vocab_size": hf_config.get("type_vocab_size", 2),
        }
        if kind == "mpnet":
            result["relative_attention_num_buckets"] = hf_config.get(
                "relative_attention_num_buckets", 32
            )
        if kind == "albert":
            result.update(
                embedding_size=hf_config["embedding_size"],
                num_hidden_groups=hf_config.get("num_hidden_groups", 1),
                inner_group_num=hf_config.get("inner_group_num", 1),
            )
        return result

    @staticmethod
    def _gemma3_config_from_hf(hf_config):
        if not hf_config.get("use_bidirectional_attention"):
            raise ValueError(
                "gemma3_text sentence embedding checkpoints are supported only as "
                "bidirectional encoders (use_bidirectional_attention=true); this "
                "config describes a causal decoder."
            )
        num_layers = hf_config["num_hidden_layers"]
        pattern = hf_config.get(
            "_sliding_window_pattern", hf_config.get("sliding_window_pattern", 6)
        )
        layer_types = hf_config.get("layer_types")
        if layer_types:
            if "full_attention" in layer_types:
                pattern = layer_types.index("full_attention") + 1
            else:
                pattern = num_layers + 1
            expected = [
                "sliding_attention" if (i + 1) % pattern else "full_attention"
                for i in range(num_layers)
            ]
            if list(layer_types) != expected:
                raise ValueError(f"Unsupported gemma3_text layer_types: {layer_types}")
        rope = hf_config.get("rope_parameters") or {}
        global_rope = rope.get("full_attention") or {}
        local_rope = rope.get("sliding_attention") or {}
        scaling = hf_config.get("rope_scaling") or {}
        for spec in (global_rope, local_rope, scaling):
            if spec.get("rope_type", "default") != "default":
                raise ValueError(f"Unsupported gemma3_text rope scaling: {spec}")
        return {
            "backbone_type": "gemma3_text",
            "vocab_size": hf_config["vocab_size"],
            "embed_dim": hf_config["hidden_size"],
            "num_layers": num_layers,
            "num_heads": hf_config["num_attention_heads"],
            "num_kv_heads": hf_config["num_key_value_heads"],
            "head_dim": hf_config["head_dim"],
            "mlp_dim": hf_config["intermediate_size"],
            "max_position_embeddings": hf_config["max_position_embeddings"],
            "max_seq_len": hf_config["max_position_embeddings"],
            "hidden_act": hf_config.get("hidden_activation", "gelu_pytorch_tanh"),
            "layer_norm_eps": hf_config.get("rms_norm_eps", 1e-6),
            "pad_token_id": hf_config.get("pad_token_id", 0),
            "query_pre_attn_scalar": hf_config.get("query_pre_attn_scalar", 256.0),
            "sliding_window": hf_config.get("sliding_window", 512),
            "sliding_window_pattern": pattern,
            "rope_theta": global_rope.get(
                "rope_theta", hf_config.get("rope_theta", 1000000.0)
            ),
            "rope_local_theta": local_rope.get(
                "rope_theta", hf_config.get("rope_local_base_freq", 10000.0)
            ),
        }

    @staticmethod
    def _embedding_gemma2_config_from_hf(hf_config):
        text = hf_config.get("text_config", hf_config)
        num_layers = text["num_hidden_layers"]
        layer_types = text.get("layer_types") or [
            "sliding_attention" if (i + 1) % 6 else "full_attention"
            for i in range(num_layers)
        ]
        # transformers stores the wider global layers as per-layer overrides.
        overrides = {int(k): v for k, v in (text.get("per_layer_config") or {}).items()}
        geometry = {"sliding_attention": set(), "full_attention": set()}
        for i, layer_type in enumerate(layer_types):
            layer = {**text, **overrides.get(i, {})}
            geometry[layer_type].add((layer["head_dim"], layer["num_key_value_heads"]))
        for layer_type, found in geometry.items():
            if len(found) > 1:
                raise ValueError(
                    f"{layer_type} layers must share one head_dim and "
                    f"num_key_value_heads, got {sorted(found)}"
                )
        base = (text["head_dim"], text["num_key_value_heads"])
        head_dim, num_kv_heads = next(iter(geometry["sliding_attention"]), base)
        global_head_dim, num_global_kv_heads = next(
            iter(geometry["full_attention"]), base
        )
        rope = text.get("rope_parameters") or {}
        thetas = {}
        for layer_type, default in (
            ("full_attention", 1000000.0),
            ("sliding_attention", 10000.0),
        ):
            spec = rope.get(layer_type) or {}
            if spec.get("rope_type", "default") != "default":
                raise ValueError(f"Unsupported EmbeddingGemma 2 rope: {spec}")
            thetas[layer_type] = spec.get("rope_theta", default)
        return {
            "backbone_type": "embedding_gemma2",
            "vocab_size": text["vocab_size"],
            "embed_dim": text["hidden_size"],
            "mlp_dim": text["intermediate_size"],
            "num_layers": num_layers,
            "num_heads": text["num_attention_heads"],
            "num_kv_heads": num_kv_heads,
            "num_global_kv_heads": num_global_kv_heads,
            "head_dim": head_dim,
            "global_head_dim": global_head_dim,
            "hidden_size_per_layer_input": text["hidden_size_per_layer_input"],
            "embedding_dim": text["embedding_dim"],
            "sliding_window": text["sliding_window"],
            "layer_types": list(layer_types),
            "rope_theta": thetas["full_attention"],
            "rope_local_theta": thetas["sliding_attention"],
            "hidden_act": text.get("hidden_activation", "gelu_pytorch_tanh"),
            "layer_norm_eps": text.get("rms_norm_eps", 1e-6),
            "pad_token_id": text.get("pad_token_id", 0),
            "max_position_embeddings": text["max_position_embeddings"],
            # Sentence Transformers' limit when the repo does not declare its own.
            "max_seq_len": text["max_position_embeddings"],
        }

    @classmethod
    def transfer_from_hf(cls, keras_model, state_dict):
        from .convert_sentence_transformer_hf_to_keras import (
            transfer_sentence_transformer_weights,
        )

        transfer_sentence_transformer_weights(keras_model, state_dict)

    @classmethod
    def from_hf(
        cls,
        hf_id,
        load_weights=True,
        variant=None,
        skip_mismatch=False,
        quantization=None,
        **kwargs,
    ):
        """Load from a Sentence-Transformers (or plain MPNet) Hub repo.

        Reads the backbone ``config.json`` via the base loader, then overlays
        pooling / normalize / ``max_seq_len`` from ``modules.json``,
        ``*_Pooling/config.json``, and ``sentence_bert_config.json`` when present.
        """
        from huggingface_hub import HfApi, hf_hub_download

        token = os.environ.get("HF_TOKEN")
        revision = kwargs.pop("revision", None)
        if variant is not None:
            raise ValueError("variant= is not used for Sentence Transformers Hub repos")
        # Resolve once: config, module metadata, tokenizer and weight files must
        # describe the same commit even if the upstream default branch moves.
        if not (isinstance(revision, str) and re.fullmatch(r"[0-9a-f]{40}", revision)):
            revision = HfApi(token=token).model_info(hf_id, revision=revision).sha
        with open(
            hf_hub_download(hf_id, "config.json", token=token, revision=revision)
        ) as f:
            hf_config = json.load(f)
        cls.assert_hf_model_type(hf_id, hf_config)
        if hf_config["model_type"] == "sentence_transformer":
            raise ValueError(
                "Use the ZeroModels repo loader for a converted checkpoint"
            )
        sidecar, dense_paths = cls._st_sidecar_kwargs(
            hf_id, token=token, revision=revision
        )
        model_kwargs = cls.config_from_hf(hf_config)
        model_kwargs.update(sidecar)
        model_kwargs.update(kwargs)
        model = cls(**model_kwargs)
        model.source_revision = revision
        if not load_weights:
            return model
        state_dict = download_hf_state_dict(hf_id, token=token, revision=revision)
        completed = False
        try:
            if dense_paths:
                from .convert_sentence_transformer_hf_to_keras import (
                    load_dense_state_dict,
                )

                model._st_dense_states = [
                    load_dense_state_dict(hf_id, path, token=token, revision=revision)
                    for path in dense_paths
                ]
            with skip_mismatched_weights(skip_mismatch) as skipped:
                cls._quantized_transfer(model, state_dict, quantization, skip_mismatch)
            completed = True
        finally:
            close = getattr(state_dict, "close", None)
            if callable(close):
                close(completed=completed)
            if hasattr(model, "_st_dense_states"):
                del model._st_dense_states
        warn_skipped(skipped)
        return model

    @classmethod
    def _st_sidecar_kwargs(cls, hf_id, token=None, revision=None):
        """Parse Sentence-Transformers module configs into constructor kwargs."""
        from huggingface_hub import hf_hub_download
        from huggingface_hub.utils import EntryNotFoundError

        out = {}
        try:
            path = hf_hub_download(
                hf_id,
                "config_sentence_transformers.json",
                token=token,
                revision=revision,
            )
            with open(path, "r") as f:
                st_config = json.load(f)
            if st_config.get("similarity_fn_name") is not None:
                out["similarity_fn_name"] = st_config["similarity_fn_name"]
        except EntryNotFoundError:
            pass
        try:
            path = hf_hub_download(
                hf_id, "sentence_bert_config.json", token=token, revision=revision
            )
            with open(path, "r") as f:
                sbert = json.load(f)
            if sbert.get("max_seq_length") is not None:
                out["max_seq_len"] = int(sbert["max_seq_length"])
        except EntryNotFoundError:
            pass

        modules = None
        try:
            path = hf_hub_download(
                hf_id, "modules.json", token=token, revision=revision
            )
            with open(path, "r") as f:
                modules = json.load(f)
        except EntryNotFoundError:
            modules = None

        if modules is None:
            raise ValueError(
                f"{hf_id} has no modules.json; it is not a Sentence Transformers checkpoint"
            )
        types = [MODULE_TYPES.get(mod.get("type")) for mod in modules]
        num_dense = types.count("Dense")
        if (
            types[:2] != ["Transformer", "Pooling"]
            or num_dense > 2
            or types[2:]
            not in (["Dense"] * num_dense, ["Dense"] * num_dense + ["Normalize"])
        ):
            raise ValueError(
                f"Unsupported Sentence Transformers module recipe in {hf_id}: "
                f"{[mod.get('type') for mod in modules]}"
            )
        out["pooling"] = cls._pooling_from_module_dir(
            hf_id, modules[1].get("path"), token=token, revision=revision
        )
        out["normalize_embeddings"] = types[-1] == "Normalize"
        dense_paths = [mod.get("path") for mod in modules[2 : 2 + num_dense]]
        if dense_paths:
            denses = [
                cls._dense_config(hf_id, path, token=token, revision=revision)
                for path in dense_paths
            ]
            activations = []
            for dense in denses:
                activation = dense.get("activation_function")
                if activation in (None, "torch.nn.modules.linear.Identity"):
                    activations.append("linear")
                elif activation == "torch.nn.modules.activation.Tanh":
                    activations.append("tanh")
                else:
                    raise ValueError(
                        "Unsupported Sentence Transformers Dense activation: "
                        f"{activation}"
                    )
            biases = {bool(dense.get("bias", True)) for dense in denses}
            if len(biases) != 1 or any(a != "linear" for a in activations[:-1]):
                raise ValueError(
                    f"Unsupported Sentence Transformers Dense stack in {hf_id}: {denses}"
                )
            out["projection_use_bias"] = biases.pop()
            out["projection_activation"] = activations[-1]
            out["projection_dim"] = int(denses[-1]["out_features"])
            if num_dense == 2:
                out["projection_hidden_dim"] = int(denses[0]["out_features"])
        return out, dense_paths

    @classmethod
    def _pooling_from_module_dir(cls, hf_id, rel_path, token=None, revision=None):
        from huggingface_hub import hf_hub_download

        filename = "config.json" if not rel_path else f"{rel_path}/config.json"
        path = hf_hub_download(hf_id, filename, token=token, revision=revision)
        with open(path, "r") as f:
            cfg = json.load(f)
        if "pooling_mode" in cfg:  # sentence-transformers >= 5.4
            modes = cfg["pooling_mode"]
            selected = [modes] if isinstance(modes, str) else list(modes)
        else:
            flags = {
                "cls": "pooling_mode_cls_token",
                "mean": "pooling_mode_mean_tokens",
                "max": "pooling_mode_max_tokens",
                "mean_sqrt_len_tokens": "pooling_mode_mean_sqrt_len_tokens",
                "weightedmean": "pooling_mode_weightedmean_tokens",
                "lasttoken": "pooling_mode_lasttoken",
            }
            selected = [name for name, flag in flags.items() if cfg.get(flag)]
        if (
            len(selected) != 1
            or selected[0] not in ("cls", "mean", "max")
            or cfg.get("include_prompt") is False
        ):
            raise ValueError(f"Unsupported Sentence Transformers pooling config: {cfg}")
        return selected[0]

    @classmethod
    def _dense_config(cls, hf_id, rel_path, token=None, revision=None):
        from huggingface_hub import hf_hub_download

        filename = "config.json" if not rel_path else f"{rel_path}/config.json"
        path = hf_hub_download(hf_id, filename, token=token, revision=revision)
        with open(path, "r") as f:
            return json.load(f)

    def encode(self, texts, tokenizer, normalize=None, batch_size=32):
        """Embed ``texts`` and return a numpy array ``(N, D)``.

        Args:
            texts: String or list of strings.
            tokenizer: :class:`ZMSentenceTransformerTokenizer` (or any callable that
                returns ``input_ids`` / ``attention_mask``).
            normalize: Override config L2-normalize. ``None`` keeps model output.
            batch_size: Encode in chunks of this size.
        """
        import numpy as np

        if isinstance(texts, str):
            texts = [texts]
        texts = list(texts)
        chunks = []
        for start in range(0, len(texts), batch_size):
            batch = texts[start : start + batch_size]
            inputs = tokenizer(batch)
            out = self(inputs, training=False)
            emb = ops.convert_to_numpy(out["embeddings"])
            if normalize is False and self.normalize_embeddings:
                raise ValueError(
                    "This model has a Normalize module; encode(normalize=False) cannot undo it"
                )
            if normalize is True:
                emb = emb / np.clip(
                    np.linalg.norm(emb, axis=-1, keepdims=True), 1e-12, None
                )
            chunks.append(emb)
        if not chunks:
            return np.zeros((0, self.output_embedding_dim), dtype="float32")
        return np.concatenate(chunks, axis=0)

    def similarity(self, a, b):
        """Pairwise scores using this checkpoint's declared similarity function."""
        if self.similarity_fn_name == "dot":
            return ops.matmul(a, ops.transpose(b))
        a = ops.convert_to_tensor(a)
        b = ops.convert_to_tensor(b)
        a = a / ops.sqrt(
            ops.maximum(ops.sum(ops.square(a), axis=-1, keepdims=True), 1e-12)
        )
        b = b / ops.sqrt(
            ops.maximum(ops.sum(ops.square(b), axis=-1, keepdims=True), 1e-12)
        )
        return ops.matmul(a, ops.transpose(b))

    def get_config(self):
        config = super().get_config()
        config.update(self.config.constructor_kwargs())
        return config
