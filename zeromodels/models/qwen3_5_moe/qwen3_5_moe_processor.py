import keras

from zeromodels.models.qwen3_vl.qwen3_vl_processor import Qwen3VLProcessor

from .qwen3_5_moe_tokenizer import Qwen3_5MoeTokenizer


@keras.saving.register_keras_serializable(package="zeromodels")
class Qwen3_5MoeProcessor(Qwen3VLProcessor):
    """Qwen3.5-MoE image+text processor: :class:`Qwen3VLProcessor` (the official image
    settings are the same) with the Qwen3.5-MoE tokenizer."""

    TOKENIZER_CLS = Qwen3_5MoeTokenizer
