import keras
from keras import layers, ops

from zeromodels.base import BaseModel, BidirectionalMask, CheckpointSource
from zeromodels.base.base_mixin import inference_scope
from zeromodels.models.gemma4.gemma4_layers import Gemma4DecoderLayer, Gemma4RMSNorm
from zeromodels.models.gemma4.gemma4_model import (
    Gemma4MultimodalModel,
    Gemma4Reshape4D,
    gemma4_rope_tables,
)

from .embedding_gemma2_config import EmbeddingGemma2Config, EmbeddingGemma2TextConfig
from .embedding_gemma2_layers import (
    EmbeddingGemma2AudioFusion,
    EmbeddingGemma2Pooling,
    EmbeddingGemma2VisionFusion,
)

MEDIA_INPUTS = (
    "pixel_values",
    "pixel_position_ids",
    "pixel_values_videos",
    "video_position_ids",
    "input_features",
    "input_features_mask",
)


def embedding_gemma2_encode(
    hidden,
    attention_mask,
    *,
    per_layer_model_projection,
    per_layer_projection_norm,
    ple_reshape,
    encoder_layers,
    layer_types,
    final_norm,
    embedding_projection,
    full_mask,
    sliding_mask,
    head_dim,
    global_head_dim,
    rope_theta,
    rope_local_theta,
):
    """Run the text encoder over (already fused) input embeddings."""
    dtype = hidden.dtype
    # Projection-only Per-Layer Embeddings: unlike Gemma 4 there is no per-layer token
    # table, the signal comes from the input embeddings alone.
    ple = per_layer_model_projection(hidden)
    ple = ple_reshape(ple * ops.cast(hidden.shape[-1] ** -0.5, dtype))
    ple = per_layer_projection_norm(ple)

    position_ids = ops.cumsum(ops.ones_like(attention_mask), axis=-1) - 1
    sliding_rope = gemma4_rope_tables(
        position_ids, head_dim, head_dim, rope_local_theta, dtype
    )
    global_rope = gemma4_rope_tables(
        position_ids, global_head_dim, global_head_dim, rope_theta, dtype
    )
    full = full_mask(attention_mask)
    sliding = sliding_mask(attention_mask)
    for i, (layer, layer_type) in enumerate(zip(encoder_layers, layer_types)):
        is_global = layer_type == "full_attention"
        cos, sin = global_rope if is_global else sliding_rope
        hidden, _ = layer(
            hidden,
            cos,
            sin,
            attention_mask=full if is_global else sliding,
            per_layer_input=ple[:, :, i, :],
        )
    return embedding_projection(final_norm(hidden))


@keras.saving.register_keras_serializable(package="zeromodels")
class EmbeddingGemma2TextModel(BaseModel):
    """EmbeddingGemma 2 text encoder: the text-only part of the checkpoint.

    Gemma 4 layers run bidirectionally (5:1 sliding / global), fed by projection-only
    Per-Layer Embeddings, with a final projection to ``embedding_dim``. Returns
    ``last_hidden_state`` (per-token, ``embedding_dim`` wide) and ``embeddings`` (the
    masked mean of those, L2-normalized).

    Loads the text weights out of a full multimodal checkpoint; use
    :class:`EmbeddingGemma2Model` for images, video and audio.

    Args:
        vocab_size: Token vocabulary size.
        embed_dim: Residual-stream width.
        mlp_dim: GeGLU hidden width per layer.
        num_layers: Number of encoder blocks.
        num_heads: Query heads per layer.
        num_kv_heads / num_global_kv_heads: K/V heads on sliding / global layers.
        head_dim / global_head_dim: Per-head dim on sliding / global layers.
        hidden_size_per_layer_input: Per-Layer Embedding width.
        embedding_dim: Output width.
        sliding_window: Inclusive attention radius of the sliding layers.
        sliding_window_pattern: Every ``pattern``-th layer is global.
        layer_types: Explicit schedule, overriding ``sliding_window_pattern``.
        norm_eps: RMSNorm epsilon.
        rope_theta / rope_local_theta: Global / sliding rotary bases.
    """

    HF_MODEL_TYPE = ("embedding_gemma2", "embedding_gemma2_text")
    config_class = EmbeddingGemma2TextConfig
    default_load_dtype = "bfloat16"  # Google ships embeddinggemma-2 in bf16
    CHECKPOINT_SOURCE = CheckpointSource(
        "EmbeddingGemma2Model",
        module="zeromodels.models.embedding_gemma2.embedding_gemma2_model",
        match="path",
    )

    def __init__(
        self,
        vocab_size=262144,
        embed_dim=512,
        mlp_dim=2048,
        num_layers=24,
        num_heads=4,
        num_kv_heads=2,
        num_global_kv_heads=1,
        head_dim=256,
        global_head_dim=512,
        hidden_size_per_layer_input=512,
        embedding_dim=768,
        sliding_window=512,
        sliding_window_pattern=6,
        layer_types=None,
        norm_eps=1e-6,
        rope_theta=1000000.0,
        rope_local_theta=10000.0,
        name=None,
        **kwargs,
    ):
        for k in ("model", "hf_id", "url", "num_classes"):
            kwargs.pop(k, None)
        resolved_layer_types = (
            list(layer_types)
            if layer_types
            else [
                "sliding_attention"
                if (i + 1) % sliding_window_pattern
                else "full_attention"
                for i in range(num_layers)
            ]
        )
        if len(resolved_layer_types) != num_layers:
            raise ValueError(
                f"layer_types has {len(resolved_layer_types)} entries for "
                f"{num_layers} layers"
            )

        token_embedding = layers.Embedding(
            vocab_size, embed_dim, name="token_embedding"
        )
        encoder_layers = []
        for i, layer_type in enumerate(resolved_layer_types):
            is_global = layer_type == "full_attention"
            encoder_layers.append(
                Gemma4DecoderLayer(
                    embed_dim,
                    mlp_dim,
                    num_heads,
                    num_global_kv_heads if is_global else num_kv_heads,
                    global_head_dim if is_global else head_dim,
                    hidden_size_per_layer_input=hidden_size_per_layer_input,
                    norm_eps=norm_eps,
                    name=f"encoder_layer_{i}",
                )
            )
        parts = {
            "per_layer_model_projection": layers.Dense(
                num_layers * hidden_size_per_layer_input,
                use_bias=False,
                name="per_layer_model_projection",
            ),
            "per_layer_projection_norm": Gemma4RMSNorm(
                eps=norm_eps, name="per_layer_projection_norm"
            ),
            "ple_reshape": Gemma4Reshape4D(
                num_layers, hidden_size_per_layer_input, name="ple_reshape"
            ),
            "encoder_layers": encoder_layers,
            "final_norm": Gemma4RMSNorm(eps=norm_eps, name="final_norm"),
            "embedding_projection": layers.Dense(
                embedding_dim, use_bias=False, name="embedding_projection"
            ),
            "full_mask": BidirectionalMask(name="full_mask"),
            "sliding_mask": BidirectionalMask(sliding_window, name="sliding_mask"),
        }
        pooling = EmbeddingGemma2Pooling(name="pooling")

        inputs = {
            "input_ids": layers.Input(shape=(None,), dtype="int32", name="input_ids"),
            "attention_mask": layers.Input(
                shape=(None,), dtype="int32", name="attention_mask"
            ),
        }
        hidden = token_embedding(inputs["input_ids"]) * ops.cast(
            embed_dim**0.5, token_embedding.compute_dtype
        )
        hidden = embedding_gemma2_encode(
            hidden,
            inputs["attention_mask"],
            layer_types=resolved_layer_types,
            head_dim=head_dim,
            global_head_dim=global_head_dim,
            rope_theta=rope_theta,
            rope_local_theta=rope_local_theta,
            **parts,
        )
        super().__init__(
            inputs=inputs,
            outputs={
                "last_hidden_state": hidden,
                "embeddings": pooling(hidden, inputs["attention_mask"]),
            },
            name=name or type(self).__name__,
            **kwargs,
        )

        self.token_embedding = token_embedding
        for attr, part in parts.items():
            setattr(self, attr, part)
        self.pooling = pooling
        self.vocab_size = vocab_size
        self.embed_dim = embed_dim
        self.mlp_dim = mlp_dim
        self.num_layers = num_layers
        self.num_heads = num_heads
        self.num_kv_heads = num_kv_heads
        self.num_global_kv_heads = num_global_kv_heads
        self.head_dim = head_dim
        self.global_head_dim = global_head_dim
        self.hidden_size_per_layer_input = hidden_size_per_layer_input
        self.embedding_dim = embedding_dim
        self.sliding_window = sliding_window
        self.sliding_window_pattern = sliding_window_pattern
        self.layer_types = resolved_layer_types
        self.norm_eps = norm_eps
        self.rope_theta = rope_theta
        self.rope_local_theta = rope_local_theta

        # The blocks' sublayers are built by a concrete forward only: graph tracing
        # stops at their output specs.
        with inference_scope():
            dummy = ops.ones((1, 2), dtype="int32")
            self({"input_ids": dummy, "attention_mask": dummy})

    def embed_scaled(self, input_ids):
        return self.token_embedding(input_ids) * ops.cast(
            self.embed_dim**0.5, self.token_embedding.compute_dtype
        )

    def encode_embeds(self, inputs_embeds, attention_mask):
        """Token outputs for input embeddings that already hold the soft tokens."""
        return embedding_gemma2_encode(
            inputs_embeds,
            attention_mask,
            per_layer_model_projection=self.per_layer_model_projection,
            per_layer_projection_norm=self.per_layer_projection_norm,
            ple_reshape=self.ple_reshape,
            encoder_layers=self.encoder_layers,
            layer_types=self.layer_types,
            final_norm=self.final_norm,
            embedding_projection=self.embedding_projection,
            full_mask=self.full_mask,
            sliding_mask=self.sliding_mask,
            head_dim=self.head_dim,
            global_head_dim=self.global_head_dim,
            rope_theta=self.rope_theta,
            rope_local_theta=self.rope_local_theta,
        )

    @classmethod
    def config_from_hf(cls, hf_config):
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
            "norm_eps": text.get("rms_norm_eps", 1e-6),
            "rope_theta": thetas["full_attention"],
            "rope_local_theta": thetas["sliding_attention"],
        }

    @classmethod
    def _load_backbone_from_full(
        cls, full_cls, repo_id, load_weights=True, skip_mismatch=False, **kwargs
    ):
        """Load a hosted multimodal repo and copy its text encoder out."""
        full = full_cls.from_hub_repo(
            repo_id, load_weights=load_weights, skip_mismatch=skip_mismatch
        )
        model = cls(**{**full.text_config, **kwargs})
        if load_weights:
            source = {weight.path: weight for weight in full.language_model.weights}
            for weight in model.weights:
                weight.assign(source[weight.path])
        return model

    @classmethod
    def transfer_from_hf(cls, keras_model, hf_state_dict):
        from .convert_embedding_gemma2_hf_to_keras import (
            transfer_embedding_gemma2_weights,
        )

        transfer_embedding_gemma2_weights(keras_model, hf_state_dict)

    def get_config(self):
        config = super().get_config()
        config.update(
            {
                "vocab_size": self.vocab_size,
                "embed_dim": self.embed_dim,
                "mlp_dim": self.mlp_dim,
                "num_layers": self.num_layers,
                "num_heads": self.num_heads,
                "num_kv_heads": self.num_kv_heads,
                "num_global_kv_heads": self.num_global_kv_heads,
                "head_dim": self.head_dim,
                "global_head_dim": self.global_head_dim,
                "hidden_size_per_layer_input": self.hidden_size_per_layer_input,
                "embedding_dim": self.embedding_dim,
                "sliding_window": self.sliding_window,
                "sliding_window_pattern": self.sliding_window_pattern,
                "layer_types": list(self.layer_types),
                "norm_eps": self.norm_eps,
                "rope_theta": self.rope_theta,
                "rope_local_theta": self.rope_local_theta,
                "name": self.name,
            }
        )
        return config


@keras.saving.register_keras_serializable(package="zeromodels")
class EmbeddingGemma2Model(BaseModel):
    """EmbeddingGemma 2: text, images, video and audio in one embedding space.

    Soft tokens from Gemma 4's vision and audio towers are written over the
    ``image_token_id`` / ``video_token_id`` / ``audio_token_id`` placeholders of the
    prompt, and :class:`EmbeddingGemma2TextModel` encodes the fused sequence. Returns
    ``last_hidden_state`` (per token) and ``embeddings`` (one L2-normalized vector per
    sequence).

    ``input_ids`` and ``attention_mask`` are required; every media input is optional,
    so one model takes text-only, single-modality and interleaved batches:

    * ``pixel_values`` + ``pixel_position_ids``: image patches,
    * ``pixel_values_videos`` + ``video_position_ids``: video frames, flattened over
      the batch, through the same vision tower,
    * ``input_features`` + ``input_features_mask``: log-mel audio.

    Args:
        text_config: Keyword arguments for :class:`EmbeddingGemma2TextModel`.
        vision_config: Keyword arguments for Gemma 4's vision tower, or ``None`` to
            leave it out (no images or video).
        audio_config: Keyword arguments for Gemma 4's audio tower, or ``None``.
        image_token_id / video_token_id / audio_token_id: Placeholder ids.
        pad_token_id: Token id embedded in the placeholder slots before the merge.
    """

    HF_MODEL_TYPE = "embedding_gemma2"
    config_class = EmbeddingGemma2Config
    default_load_dtype = "bfloat16"

    def __init__(
        self,
        text_config=None,
        vision_config=None,
        audio_config=None,
        image_token_id=258880,
        video_token_id=258884,
        audio_token_id=258881,
        pad_token_id=0,
        name=None,
        **kwargs,
    ):
        for k in ("model", "hf_id", "url", "num_classes"):
            kwargs.pop(k, None)
        text_config = dict(text_config or {})
        vision_config = dict(vision_config) if vision_config else None
        audio_config = dict(audio_config) if audio_config else None

        language_model = EmbeddingGemma2TextModel(**text_config, name="language_model")
        embed_dim = language_model.embed_dim
        vision_fusion = audio_fusion = None

        def media_input(shape, name, dtype="float32"):
            return layers.Input(shape=shape, dtype=dtype, name=name, optional=True)

        inputs = {
            "input_ids": layers.Input(shape=(None,), dtype="int32", name="input_ids"),
            "attention_mask": layers.Input(
                shape=(None,), dtype="int32", name="attention_mask"
            ),
        }
        input_ids, attention_mask = inputs["input_ids"], inputs["attention_mask"]
        is_image = ops.equal(input_ids, image_token_id)
        is_video = ops.equal(input_ids, video_token_id)
        is_audio = ops.equal(input_ids, audio_token_id)
        is_media = ops.logical_or(ops.logical_or(is_image, is_video), is_audio)
        hidden = language_model.embed_scaled(
            ops.where(is_media, pad_token_id, input_ids)
        )
        if vision_config is not None:
            vision_fusion = EmbeddingGemma2VisionFusion(
                vision_config, embed_dim, name="vision_fusion"
            )
            patch_dim = 3 * vision_config.get("patch_size", 16) ** 2
            for pixels, positions, slots in (
                ("pixel_values", "pixel_position_ids", is_image),
                ("pixel_values_videos", "video_position_ids", is_video),
            ):
                inputs[pixels] = media_input((None, patch_dim), pixels)
                inputs[positions] = media_input((None, 2), positions, "int32")
                hidden = vision_fusion(
                    hidden,
                    slots,
                    pixel_values=inputs[pixels],
                    pixel_position_ids=inputs[positions],
                )
        if audio_config is not None:
            audio_fusion = EmbeddingGemma2AudioFusion(
                audio_config, embed_dim, name="audio_fusion"
            )
            audio_dim = audio_config.get("conv_channels", (128,))[0]
            inputs["input_features"] = media_input((None, audio_dim), "input_features")
            inputs["input_features_mask"] = media_input(
                (None,), "input_features_mask", "bool"
            )
            hidden = audio_fusion(
                hidden,
                is_audio,
                input_features=inputs["input_features"],
                input_features_mask=inputs["input_features_mask"],
            )
        hidden = language_model.encode_embeds(hidden, attention_mask)
        super().__init__(
            inputs=inputs,
            outputs={
                "last_hidden_state": hidden,
                "embeddings": language_model.pooling(hidden, attention_mask),
            },
            name=name or type(self).__name__,
            **kwargs,
        )

        self.text_config = text_config
        self.vision_config = vision_config
        self.audio_config = audio_config
        self.image_token_id = image_token_id
        self.video_token_id = video_token_id
        self.audio_token_id = audio_token_id
        self.pad_token_id = pad_token_id
        self.language_model = language_model
        self.vision_fusion = vision_fusion
        self.audio_fusion = audio_fusion

        # The towers' sublayers are built by a concrete forward only: graph tracing
        # stops at the fusion layers' output specs.
        if vision_config is not None or audio_config is not None:
            with inference_scope():
                self.build_for_transfer()

    def __call__(self, inputs, *args, **kwargs):
        if isinstance(inputs, dict) and isinstance(
            getattr(self, "_inputs_struct", None), dict
        ):
            absent = [
                key
                for key in MEDIA_INPUTS
                if inputs.get(key) is not None and key not in self._inputs_struct
            ]
            if absent:
                raise ValueError(
                    f"{self.name} was built without the tower that reads {absent}; "
                    "build it with the matching vision_config / audio_config."
                )
            # Media left out of the call are passed on as None.
            inputs = {
                key: inputs.get(key)
                for key in self._inputs_struct
                if key in inputs or key in MEDIA_INPUTS
            }
        return super().__call__(inputs, *args, **kwargs)

    def build_for_transfer(self):
        """Create every tower weight with one minimal image + audio forward."""
        ids = [1]
        dummy = {}
        if self.vision_config is not None:
            patch = self.vision_config.get("patch_size", 16)
            pool = self.vision_config.get("pooling_kernel_size", 3)
            grid = ops.meshgrid(ops.arange(pool), ops.arange(pool), indexing="xy")
            dummy["pixel_values"] = ops.zeros(
                (1, pool * pool, 3 * patch * patch), dtype="float32"
            )
            dummy["pixel_position_ids"] = ops.cast(
                ops.reshape(ops.stack(grid, axis=-1), (1, pool * pool, 2)), "int32"
            )
            ids += [self.image_token_id]
        if self.audio_config is not None:
            chunk = self.audio_config.get("chunk_size", 12)
            mel = self.audio_config.get("conv_channels", (128,))[0]
            dummy["input_features"] = ops.zeros((1, 4 * chunk, mel), dtype="float32")
            dummy["input_features_mask"] = ops.ones((1, 4 * chunk), dtype="bool")
            ids += [self.audio_token_id] * chunk
        dummy["input_ids"] = ops.convert_to_tensor([ids], dtype="int32")
        dummy["attention_mask"] = ops.ones_like(dummy["input_ids"])
        self(dummy)

    @classmethod
    def config_from_hf(cls, hf_config):
        vision = hf_config.get("vision_config")
        audio = hf_config.get("audio_config")
        return {
            "text_config": EmbeddingGemma2TextModel.config_from_hf(hf_config),
            "vision_config": Gemma4MultimodalModel.vision_config_from_hf(vision)
            if vision
            else None,
            "audio_config": Gemma4MultimodalModel.audio_config_from_hf(audio)
            if audio
            else None,
            "image_token_id": hf_config.get("image_token_id", 258880),
            "video_token_id": hf_config.get("video_token_id", 258884),
            "audio_token_id": hf_config.get("audio_token_id", 258881),
            "pad_token_id": hf_config["text_config"].get("pad_token_id", 0),
        }

    @classmethod
    def transfer_from_hf(cls, keras_model, hf_state_dict):
        EmbeddingGemma2TextModel.transfer_from_hf(keras_model, hf_state_dict)

    def get_config(self):
        config = super().get_config()
        config.update(
            {
                "text_config": self.text_config,
                "vision_config": self.vision_config,
                "audio_config": self.audio_config,
                "image_token_id": self.image_token_id,
                "video_token_id": self.video_token_id,
                "audio_token_id": self.audio_token_id,
                "pad_token_id": self.pad_token_id,
                "name": self.name,
            }
        )
        return config
