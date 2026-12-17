import keras

from zeromodels.models.qwen2_vl.qwen2_vl_image_processor import Qwen2VLImageProcessor
from zeromodels.models.qwen2_vl.qwen2_vl_processor import Qwen2VLProcessor


@keras.saving.register_keras_serializable(package="zeromodels")
class Qwen3VLProcessor(Qwen2VLProcessor):
    """Qwen3-VL image+text processor: like :class:`Qwen2VLProcessor` but with the
    Qwen3-VL image settings (16px patch, ``[0.5] * 3`` normalization, larger images).

    Images are resized to hold between ``min_pixels`` and ``max_pixels``. Vision
    memory grows with the square of the image area: lower ``max_pixels`` if large
    images do not fit.
    """

    def __init__(
        self,
        hf_id=None,
        patch_size=16,
        spatial_merge_size=2,
        temporal_patch_size=2,
        min_pixels=256 * 256,
        max_pixels=4096 * 4096,
        image_processor=None,
        **kwargs,
    ):
        image_processor = image_processor or Qwen2VLImageProcessor(
            patch_size=patch_size,
            spatial_merge_size=spatial_merge_size,
            temporal_patch_size=temporal_patch_size,
            min_pixels=min_pixels,
            max_pixels=max_pixels,
            image_mean=(0.5, 0.5, 0.5),
            image_std=(0.5, 0.5, 0.5),
        )
        super().__init__(
            hf_id=hf_id,
            patch_size=patch_size,
            spatial_merge_size=spatial_merge_size,
            temporal_patch_size=temporal_patch_size,
            image_processor=image_processor,
            **kwargs,
        )
        self.min_pixels = min_pixels
        self.max_pixels = max_pixels

    @classmethod
    def from_hub_repo(cls, repo_id, **kwargs):
        # The released repos' zm_preprocessor.json holds Qwen2-VL's patch size and
        # image size limits, so only the tokenizer comes from the repo.
        kwargs.setdefault("tokenizer", cls.TOKENIZER_CLS.from_weights(repo_id))
        return cls(**kwargs)

    def get_config(self):
        config = super().get_config()
        config.update({"min_pixels": self.min_pixels, "max_pixels": self.max_pixels})
        return config
