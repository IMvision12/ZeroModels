from zeromodels.base import BaseConfig


class DeepseekV3Config(BaseConfig):
    """Typed config for DeepSeek-V3 (MLA + DeepSeekMoE)."""

    model_type = "deepseek_v3"

    vocab_size: int = 129280
    embed_dim: int = 7168
    num_layers: int = 61
    num_heads: int = 128
    mlp_dim: int = 18432
    moe_mlp_dim: int = 2048
    num_experts: int = 256
    num_experts_per_tok: int = 8
    n_shared_experts: int = 1
    n_group: int = 8
    topk_group: int = 4
    norm_topk_prob: bool = True
    routed_scaling_factor: float = 2.5
    first_k_dense: int = 3
    q_lora_rank: int = 1536
    kv_lora_rank: int = 512
    qk_nope_head_dim: int = 128
    qk_rope_head_dim: int = 64
    v_head_dim: int = 128
    rope_theta: float = 10000.0
    rope_scaling: dict = None
    norm_eps: float = 1e-06
    max_position_embeddings: int = 163840
    tie_embeddings: bool = False
