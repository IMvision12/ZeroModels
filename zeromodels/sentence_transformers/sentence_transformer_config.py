from typing import Optional

from zeromodels.base import BaseConfig


class SentenceTransformerConfig(BaseConfig):
    """Configuration for :class:`ZMSentenceTransformer`.

    A Sentence-Transformers-style stack: encoder backbone + pooling (+ optional
    dense projection) + optional L2 normalize. ``backbone_type`` selects which
    ZeroModels encoder family builds the tower.

    Fields mirror the flat model constructor and serialize into ``zm_config.json``.
    """

    model_type = "sentence_transformer"

    backbone_type: str = "mpnet"
    vocab_size: int = 30527
    embed_dim: int = 768
    num_layers: int = 12
    num_heads: int = 12
    mlp_dim: int = 3072
    max_position_embeddings: int = 514
    relative_attention_num_buckets: int = 32
    hidden_act: str = "gelu"
    layer_norm_eps: float = 1e-5
    pad_token_id: int = 1
    type_vocab_size: int = 2
    embedding_size: Optional[int] = None
    num_hidden_groups: int = 1
    inner_group_num: int = 1
    # gemma3_text and embedding_gemma2 backbones (EmbeddingGemma)
    num_kv_heads: Optional[int] = None
    head_dim: Optional[int] = None
    query_pre_attn_scalar: float = 256.0  # gemma3_text only
    # Full width of the window for gemma3_text, reach on either side for embedding_gemma2
    sliding_window: int = 512
    sliding_window_pattern: int = 6
    rope_theta: float = 1000000.0
    rope_local_theta: float = 10000.0
    # embedding_gemma2 backbone only
    num_global_kv_heads: Optional[int] = None
    global_head_dim: Optional[int] = None
    hidden_size_per_layer_input: Optional[int] = None
    embedding_dim: Optional[int] = None
    layer_types: Optional[list] = None
    dropout: float = 0.0
    attention_dropout: float = 0.0

    pooling: str = "mean"
    normalize_embeddings: bool = True
    projection_hidden_dim: Optional[int] = None
    projection_dim: Optional[int] = None
    projection_use_bias: bool = True
    projection_activation: str = "linear"
    similarity_fn_name: str = "cosine"
    max_seq_len: int = 384


# resolvable by the Auto loaders (AutoZMConfig); not part of the package API
__all__ = ["SentenceTransformerConfig"]
