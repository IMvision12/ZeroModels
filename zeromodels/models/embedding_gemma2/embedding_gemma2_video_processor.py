import keras
import numpy as np
from keras import ops

from zeromodels.models.gemma4.gemma4_image_processor import Gemma4ImageProcessor
from zeromodels.utils.video_util import load_video


@keras.saving.register_keras_serializable(package="zeromodels")
class EmbeddingGemma2VideoProcessor(Gemma4ImageProcessor):
    """Turns videos into patches, one Gemma 4 image per sampled frame.

    Video files are sampled at ``fps`` frames per second; already-decoded frames carry
    no frame rate, so all of them are kept. Either way, more than ``max_frames`` frames
    are thinned out evenly. Returns, with the frames of all videos concatenated,
    ``{"pixel_values_videos": (frames, max_patches, patch_size**2 * 3),
    "video_position_ids": (frames, max_patches, 2),
    "num_frames_per_video": [int, ...], "num_soft_tokens_per_video": [int, ...]}``
    (the last one is per frame of that video).

    Args:
        max_soft_tokens: Vision tokens per frame. Defaults to ``140``.
        fps: Frames sampled per second of video. Defaults to ``1``.
        max_frames: Most frames kept per video. Defaults to ``32``.
        **kwargs: See :class:`Gemma4ImageProcessor`.
    """

    def __init__(self, max_soft_tokens=140, fps=1, max_frames=32, **kwargs):
        super().__init__(max_soft_tokens=max_soft_tokens, **kwargs)
        self.fps = fps
        self.max_frames = max_frames

    def sample_indices(self, metadata, **kwargs):
        total = metadata.total_num_frames
        if self.fps is None or not metadata.fps or not metadata.duration:
            indices = np.arange(total)
        else:
            step = metadata.fps / self.fps
            count = max(1, int(metadata.duration * self.fps))
            indices = np.array([min(total - 1, int(i * step)) for i in range(count)])
        if self.max_frames is not None and len(indices) > self.max_frames:
            keep = np.linspace(0, len(indices) - 1, self.max_frames, dtype=int)
            indices = indices[keep]
        return indices.astype(int)

    def load_frames(self, video):
        if isinstance(video, (list, tuple)):
            video = np.stack([np.asarray(self.to_pil(frame)) for frame in video])
        frames, metadata = load_video(video, sample_indices_fn=self.sample_indices)
        if metadata.video_backend == "passthrough":
            frames = frames[self.sample_indices(metadata)]
        return list(frames)

    def call(self, videos):
        if not isinstance(videos, (list, tuple)):
            videos = [videos]
        patches, positions, frame_counts, soft_tokens = [], [], [], []
        for video in videos:
            out = super().call(self.load_frames(video))
            patches.append(out["pixel_values"])
            positions.append(out["image_position_ids"])
            frame_counts.append(len(out["num_soft_tokens_per_image"]))
            soft_tokens.append(out["num_soft_tokens_per_image"][0])
        return {
            "pixel_values_videos": ops.concatenate(patches, axis=0),
            "video_position_ids": ops.concatenate(positions, axis=0),
            "num_frames_per_video": frame_counts,
            "num_soft_tokens_per_video": soft_tokens,
        }

    def get_config(self):
        config = super().get_config()
        config.update({"fps": self.fps, "max_frames": self.max_frames})
        return config
