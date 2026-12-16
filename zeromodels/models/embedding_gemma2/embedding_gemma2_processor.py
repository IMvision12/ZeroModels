import inspect

import keras
import numpy as np
from keras import ops

from zeromodels.base import BaseProcessor
from zeromodels.models.gemma4.gemma4_audio_feature_extractor import (
    Gemma4AudioFeatureExtractor,
)
from zeromodels.models.gemma4.gemma4_image_processor import Gemma4ImageProcessor

from .embedding_gemma2_tokenizer import EmbeddingGemma2Tokenizer
from .embedding_gemma2_video_processor import EmbeddingGemma2VideoProcessor


@keras.saving.register_keras_serializable(package="zeromodels")
class EmbeddingGemma2Processor(BaseProcessor):
    """Text, images, video and audio -> inputs for :class:`EmbeddingGemma2Model`.

    Mark where each media item goes with ``<|image|>``, ``<|video|>`` or ``<|audio|>``
    in ``text``; every marker is expanded to that item's run of soft tokens. Media are
    passed as flat lists across the whole batch, in marker order::

        processor(text=["A red bag", "Shoes <|image|>"], images=[shoes])

    Without ``text`` each media item becomes its own sequence, so the model returns one
    embedding per item. To put several items into one embedding, pass nested lists (one
    inner list per sequence) or write the markers out in ``text``. ``conversation``
    takes chat messages instead, one conversation or a list of them.

    Args:
        hf_id: Hub repo for the tokenizer's ``tokenizer.json``.
        tokenizer / image_processor / video_processor / feature_extractor: Optional
            pre-built parts.
    """

    TOKENIZER_CLS = EmbeddingGemma2Tokenizer
    IMAGE_PROCESSOR_CLS = Gemma4ImageProcessor
    FEATURE_EXTRACTOR_CLS = Gemma4AudioFeatureExtractor
    COMPONENTS = (
        "tokenizer",
        "image_processor",
        "video_processor",
        "feature_extractor",
    )

    def __init__(
        self,
        hf_id=None,
        tokenizer=None,
        image_processor=None,
        video_processor=None,
        feature_extractor=None,
        **kwargs,
    ):
        super().__init__(**kwargs)
        self.hf_id = hf_id
        self.tokenizer = tokenizer or EmbeddingGemma2Tokenizer(hf_id=hf_id)
        self.image_processor = image_processor or Gemma4ImageProcessor()
        self.video_processor = video_processor or EmbeddingGemma2VideoProcessor()
        self.feature_extractor = feature_extractor or Gemma4AudioFeatureExtractor()

    @classmethod
    def from_hf(cls, repo, **kwargs):
        return cls(hf_id=repo, **kwargs)

    @classmethod
    def from_hub_repo(cls, repo_id, **kwargs):
        # One zm_preprocessor.json cannot describe three media processors, so it holds
        # the image settings and the others use the checkpoint's fixed defaults.
        from zeromodels.conversion.zm_config import load_zm_preprocessor

        repo_id = repo_id.rstrip("/")
        if "tokenizer" not in kwargs:
            kwargs["tokenizer"] = cls.TOKENIZER_CLS.from_weights(repo_id)
        if "image_processor" not in kwargs:
            spec = load_zm_preprocessor(repo_id) or {}
            known = inspect.signature(cls.IMAGE_PROCESSOR_CLS.__init__).parameters
            kwargs["image_processor"] = cls.IMAGE_PROCESSOR_CLS(
                **{k: v for k, v in spec.items() if k in known}
            )
        return cls(**kwargs)

    def extract_media(self, conversations):
        """Every image, video and audio clip of the conversations, in marker order."""
        found = {"image": [], "video": [], "audio": []}
        for conversation in conversations:
            for message in conversation:
                content = message["content"]
                if isinstance(content, str) or message["role"] == "system":
                    continue
                for item in content:
                    kind = item.get("type")
                    if kind not in found:
                        continue
                    media = item.get(kind, item.get("path", item.get("url")))
                    if media is None:
                        raise ValueError(
                            f"A {kind!r} content item needs a {kind!r}, 'path' or "
                            "'url' entry."
                        )
                    found[kind].append(media)
        return [found[kind] or None for kind in ("image", "video", "audio")]

    @staticmethod
    def load_audio(clip):
        if isinstance(clip, str):
            import soundfile as sf

            clip, rate = sf.read(clip, dtype="float32", always_2d=True)
            if rate != 16000:
                raise ValueError(f"Audio must be sampled at 16 kHz, got {rate} Hz.")
            clip = clip.mean(axis=1)
        return np.asarray(clip, dtype="float32").reshape(-1)

    @staticmethod
    def load_image(image):
        if isinstance(image, str):
            from zeromodels.utils.image_util import load_image

            return load_image(image)
        return image

    @staticmethod
    def is_item(value, ndim):
        """Whether ``value`` is one media item rather than a list of them."""
        if isinstance(value, (list, tuple)):
            if not len(value) or isinstance(value[0], (str, list, tuple)):
                return False
            # A plain list of numbers is an audio clip, a list of images a video.
            if ndim == 1:
                return np.isscalar(value[0])
            return ndim == 4 and getattr(value[0], "ndim", 3) == 3
        return getattr(value, "ndim", ndim) <= ndim

    def flatten_media(self, media, ndim):
        """Flat list of items, plus the item count of each sequence."""
        if media is None:
            return [], None
        if isinstance(media, str) or self.is_item(media, ndim):
            media = [media]
        items, counts = [], []
        for entry in media:
            nested = isinstance(entry, (list, tuple)) and not self.is_item(entry, ndim)
            entry = list(entry) if nested else [entry]
            items.extend(entry)
            counts.append(len(entry))
        return items, counts

    def num_audio_tokens(self, mask):
        """Soft tokens left after the audio tower's two stride-2 convolutions."""
        mask = np.asarray(ops.convert_to_numpy(mask)).astype(bool).reshape(-1)
        return int(mask[::2][::2].sum())

    def call(self, text=None, images=None, videos=None, audio=None, conversation=None):
        tok = self.tokenizer
        if conversation is not None:
            if text is not None:
                raise ValueError("Pass either `text` or `conversation`, not both.")
            conversations = self.normalize_conversations(conversation)
            text = [tok.apply_chat_template(c) for c in conversations]
            found = self.extract_media(conversations)
            images, videos, audio = (
                given if given is not None else extracted
                for given, extracted in zip((images, videos, audio), found)
            )
        images, image_counts = self.flatten_media(images, 3)
        videos, video_counts = self.flatten_media(videos, 4)
        audio, audio_counts = self.flatten_media(audio, 1)
        if text is None:
            given = [
                (marker, counts)
                for marker, counts in (
                    (tok.image_token, image_counts),
                    (tok.video_token, video_counts),
                    (tok.audio_token, audio_counts),
                )
                if counts is not None
            ]
            if not given:
                raise ValueError(
                    "Provide at least one of `text`, `images`, `videos`, `audio` or "
                    "`conversation`."
                )
            if len({len(counts) for _, counts in given}) > 1:
                raise ValueError(
                    "Without `text`, every modality needs the same number of entries: "
                    f"got {[len(counts) for _, counts in given]}."
                )
            text = [
                " ".join(marker for marker, counts in given for _ in range(counts[i]))
                for i in range(len(given[0][1]))
            ]
        texts = [text] if isinstance(text, str) else list(text)

        out = {}
        runs = {tok.image_token: [], tok.video_token: [], tok.audio_token: []}
        if images:
            inputs = self.image_processor([self.load_image(image) for image in images])
            out["pixel_values"] = inputs["pixel_values"]
            out["pixel_position_ids"] = ops.cast(inputs["image_position_ids"], "int32")
            runs[tok.image_token] = [
                f"{tok.boi_token}{tok.image_token * n}{tok.eoi_token}"
                for n in inputs["num_soft_tokens_per_image"]
            ]
        if videos:
            inputs = self.video_processor(videos)
            out["pixel_values_videos"] = inputs["pixel_values_videos"]
            out["video_position_ids"] = ops.cast(inputs["video_position_ids"], "int32")
            runs[tok.video_token] = [
                f"{tok.boi_token}{tok.video_token * n}{tok.eoi_token}" * frames
                for n, frames in zip(
                    inputs["num_soft_tokens_per_video"], inputs["num_frames_per_video"]
                )
            ]
        if audio:
            inputs = self.feature_extractor([self.load_audio(clip) for clip in audio])
            mask = inputs["input_features_mask"]
            out["input_features"] = inputs["input_features"]
            out["input_features_mask"] = ops.cast(mask, "bool")
            runs[tok.audio_token] = [
                f"{tok.boa_token}{tok.audio_token * self.num_audio_tokens(mask[i])}"
                f"{tok.eoa_token}"
                for i in range(len(audio))
            ]
        dealt = [self.deal_per_text(texts, marker, run) for marker, run in runs.items()]
        for marker, per_text in zip(runs, dealt):
            for i, run in enumerate(per_text):
                head, *tails = texts[i].split(marker)
                texts[i] = head + "".join(r + t for r, t in zip(run, tails))

        out.update(tok(texts))
        return out

    def get_config(self):
        config = super().get_config()
        config.update({"hf_id": self.hf_id})
        return config
