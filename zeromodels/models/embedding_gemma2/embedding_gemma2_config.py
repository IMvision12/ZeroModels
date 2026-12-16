from zeromodels.base import BaseConfig
from zeromodels.models.gemma4.gemma4_config import Gemma4AudioConfig, Gemma4VisionConfig


class EmbeddingGemma2TextConfig(BaseConfig):
    r"""Text-encoder config for EmbeddingGemma 2 (the ``text_config`` sub-config).

    Gemma 4's layer recipe run as a bidirectional encoder: sliding layers
    (``head_dim`` 256, ``num_kv_heads`` 2) alternate 5:1 with global layers
    (``global_head_dim`` 512, ``num_global_kv_heads`` 1), every layer takes a
    projection-only Per-Layer Embedding, and a final projection widens the tokens to
    ``embedding_dim``.

    Args:
        vocab_size (`int`, *optional*, defaults to 262144):
            Token vocabulary size.
        embed_dim (`int`, *optional*, defaults to 512):
            Residual-stream width.
        mlp_dim (`int`, *optional*, defaults to 2048):
            GeGLU hidden width per layer.
        num_layers (`int`, *optional*, defaults to 24):
            Number of encoder blocks.
        num_heads (`int`, *optional*, defaults to 4):
            Query heads per layer.
        num_kv_heads (`int`, *optional*, defaults to 2):
            K/V heads on sliding layers.
        num_global_kv_heads (`int`, *optional*, defaults to 1):
            K/V heads on global layers.
        head_dim (`int`, *optional*, defaults to 256):
            Sliding-layer per-head dim.
        global_head_dim (`int`, *optional*, defaults to 512):
            Global-layer per-head dim.
        hidden_size_per_layer_input (`int`, *optional*, defaults to 512):
            Per-Layer Embedding width, projected from the input embeddings alone.
        embedding_dim (`int`, *optional*, defaults to 768):
            Width of the token outputs and of the pooled embedding.
        sliding_window (`int`, *optional*, defaults to 512):
            Inclusive radius of the sliding layers: a token sees every other token at
            most this many positions away, on either side.
        sliding_window_pattern (`int`, *optional*, defaults to 6):
            Every ``pattern``-th layer is global when ``layer_types`` is unset.
        layer_types (`list`, *optional*):
            Explicit per-layer ``"sliding_attention"`` / ``"full_attention"`` schedule.
        norm_eps (`float`, *optional*, defaults to 1e-6):
            RMSNorm epsilon.
        rope_theta (`float`, *optional*, defaults to 1000000.0):
            Global-layer rotary base.
        rope_local_theta (`float`, *optional*, defaults to 10000.0):
            Sliding-layer rotary base."""

    model_type = "embedding_gemma2_text"

    vocab_size: int = 262144
    embed_dim: int = 512
    mlp_dim: int = 2048
    num_layers: int = 24
    num_heads: int = 4
    num_kv_heads: int = 2
    num_global_kv_heads: int = 1
    head_dim: int = 256
    global_head_dim: int = 512
    hidden_size_per_layer_input: int = 512
    embedding_dim: int = 768
    sliding_window: int = 512
    sliding_window_pattern: int = 6
    layer_types: list | None = None
    norm_eps: float = 1e-6
    rope_theta: float = 1000000.0
    rope_local_theta: float = 10000.0


class EmbeddingGemma2Config(BaseConfig):
    r"""Configuration for [`EmbeddingGemma2Model`].

    A composite config: the text encoder lives in an [`EmbeddingGemma2TextConfig`]
    (``text_config``); the vision and audio towers are Gemma 4's, so they use
    [`Gemma4VisionConfig`] and [`Gemma4AudioConfig`]. Leave a tower's config as
    ``None`` to build the model without it.

    Args:
        text_config (`EmbeddingGemma2TextConfig | dict`, *optional*):
            Text-encoder config (defaults to an `EmbeddingGemma2TextConfig`).
        vision_config (`Gemma4VisionConfig | dict`, *optional*):
            Vision tower config (images and video frames), or `None` for no tower.
        audio_config (`Gemma4AudioConfig | dict`, *optional*):
            Audio tower config, or `None` for no tower.
        image_token_id (`int`, *optional*, defaults to 258880):
            Image soft-token placeholder id.
        video_token_id (`int`, *optional*, defaults to 258884):
            Video soft-token placeholder id.
        audio_token_id (`int`, *optional*, defaults to 258881):
            Audio soft-token placeholder id.
        pad_token_id (`int`, *optional*, defaults to 0):
            Pad id used to embed multimodal slots before the soft tokens land.

    Examples:

    ```python
    >>> from zeromodels.models.embedding_gemma2 import (
    ...     EmbeddingGemma2Config,
    ...     EmbeddingGemma2Model,
    ... )

    >>> configuration = EmbeddingGemma2Config(text_config={"num_layers": 6})
    >>> model = EmbeddingGemma2Model(configuration)
    >>> configuration = model.config
    ```"""

    model_type = "embedding_gemma2"

    sub_configs = {
        "text_config": EmbeddingGemma2TextConfig,
        "vision_config": Gemma4VisionConfig,
        "audio_config": Gemma4AudioConfig,
    }
    optional_sub_configs = ("vision_config", "audio_config")

    text_config: EmbeddingGemma2TextConfig | dict | None = None
    vision_config: Gemma4VisionConfig | dict | None = None
    audio_config: Gemma4AudioConfig | dict | None = None
    image_token_id: int = 258880
    video_token_id: int = 258884
    audio_token_id: int = 258881
    pad_token_id: int = 0

    def constructor_kwargs(self):
        kw = {
            name: getattr(self, name)
            for name in self.field_names()
            if name not in self.sub_configs
        }
        for key in self.sub_configs:
            obj = getattr(self, key)
            kw[key] = obj.constructor_kwargs() if obj is not None else None
        return kw
