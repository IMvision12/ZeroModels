import keras

from zeromodels.models.qwen3_vl.qwen3_vl_processor import Qwen3VLProcessor

from .qwen3_5_tokenizer import Qwen3_5Tokenizer


@keras.saving.register_keras_serializable(package="zeromodels")
class Qwen3_5Processor(Qwen3VLProcessor):
    """Dense Qwen3.5 image+text processor: :class:`Qwen3VLProcessor` (the official image
    settings are the same) with the Qwen3.5 tokenizer."""

    TOKENIZER_CLS = Qwen3_5Tokenizer
