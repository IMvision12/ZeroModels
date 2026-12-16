import keras
from keras import layers, ops

from zeromodels.models.gemma4.gemma4_layers import Gemma4MultimodalEmbedder
from zeromodels.models.gemma4.gemma4_model import (
    Gemma4AudioModel,
    Gemma4VisionModel,
    gemma4_compact_valid,
    gemma4_scatter_soft_tokens,
    gemma4_valid_soft_tokens,
)


@keras.saving.register_keras_serializable(package="zeromodels")
class EmbeddingGemma2Pooling(layers.Layer):
    """Attention-masked mean over the tokens, then L2 normalization, in float32."""

    def call(self, hidden_states, attention_mask):
        hidden = ops.cast(hidden_states, "float32")
        mask = ops.cast(attention_mask, "float32")[..., None]
        pooled = ops.sum(hidden * mask, axis=1)
        pooled = pooled / ops.maximum(ops.sum(mask, axis=1), 1e-9)
        norm = ops.sqrt(ops.sum(ops.square(pooled), axis=-1, keepdims=True))
        return pooled / ops.maximum(norm, 1e-12)

    def compute_output_spec(self, hidden_states, attention_mask):
        shape = (hidden_states.shape[0], hidden_states.shape[-1])
        return keras.KerasTensor(shape, dtype="float32")


@keras.saving.register_keras_serializable(package="zeromodels")
class EmbeddingGemma2VisionFusion(layers.Layer):
    """Encode images (or video frames) and write them into their placeholder slots.

    Owns Gemma 4's vision tower and its projection into the text width. Patches
    marked ``(-1, -1)`` are padding: they are masked out of the tower's attention, and
    the soft tokens they pool into are dropped, so a batch may mix aspect ratios.
    ``hidden_states`` passes through untouched when ``pixel_values`` is ``None``.

    Args:
        vision_config: Keyword arguments for :class:`Gemma4VisionModel`.
        text_dim: Width of the text hidden states.
    """

    def __init__(self, vision_config, text_dim, **kwargs):
        super().__init__(**kwargs)
        self.vision_config = dict(vision_config)
        self.text_dim = text_dim
        self.vision_tower = Gemma4VisionModel(**self.vision_config, name="vision_tower")
        self.embed_vision = Gemma4MultimodalEmbedder(
            text_dim, eps=self.vision_config.get("eps", 1e-6), name="embed_vision"
        )

    def build(self, *input_shapes, **kwargs_shapes):
        # The tower builds itself on its first concrete call.
        self.built = True

    def call(
        self, hidden_states, slot_mask, pixel_values=None, pixel_position_ids=None
    ):
        if pixel_values is None:
            return hidden_states
        soft = self.embed_vision(self.vision_tower(pixel_values, pixel_position_ids))
        valid = gemma4_valid_soft_tokens(
            pixel_position_ids,
            ops.shape(soft)[1],
            self.vision_tower.pooling_kernel_size,
        )
        features = gemma4_compact_valid(soft, valid)
        return gemma4_scatter_soft_tokens(
            hidden_states, slot_mask, ops.cast(features, hidden_states.dtype)
        )

    def compute_output_spec(
        self, hidden_states, slot_mask, pixel_values=None, pixel_position_ids=None
    ):
        return keras.KerasTensor(hidden_states.shape, dtype=hidden_states.dtype)

    def get_config(self):
        config = super().get_config()
        config.update({"vision_config": self.vision_config, "text_dim": self.text_dim})
        return config


@keras.saving.register_keras_serializable(package="zeromodels")
class EmbeddingGemma2AudioFusion(layers.Layer):
    """Encode audio and write it into its placeholder slots.

    Owns Gemma 4's audio tower and its projection into the text width; padded frames
    are dropped. ``hidden_states`` passes through untouched when ``input_features`` is
    ``None``.

    Args:
        audio_config: Keyword arguments for :class:`Gemma4AudioModel`.
        text_dim: Width of the text hidden states.
    """

    def __init__(self, audio_config, text_dim, **kwargs):
        super().__init__(**kwargs)
        self.audio_config = dict(audio_config)
        self.text_dim = text_dim
        self.audio_tower = Gemma4AudioModel(**self.audio_config, name="audio_tower")
        self.embed_audio = Gemma4MultimodalEmbedder(
            text_dim, eps=self.audio_config.get("norm_eps", 1e-6), name="embed_audio"
        )

    def build(self, *input_shapes, **kwargs_shapes):
        # The tower builds itself on its first concrete call.
        self.built = True

    def call(
        self, hidden_states, slot_mask, input_features=None, input_features_mask=None
    ):
        if input_features is None:
            return hidden_states
        if input_features_mask is None:
            input_features_mask = ops.ones(ops.shape(input_features)[:2], dtype="bool")
        soft, valid = self.audio_tower(
            input_features, ops.cast(input_features_mask, "bool")
        )
        features = gemma4_compact_valid(self.embed_audio(soft), ops.cast(valid, "bool"))
        return gemma4_scatter_soft_tokens(
            hidden_states, slot_mask, ops.cast(features, hidden_states.dtype)
        )

    def compute_output_spec(
        self, hidden_states, slot_mask, input_features=None, input_features_mask=None
    ):
        return keras.KerasTensor(hidden_states.shape, dtype=hidden_states.dtype)

    def get_config(self):
        config = super().get_config()
        config.update({"audio_config": self.audio_config, "text_dim": self.text_dim})
        return config
