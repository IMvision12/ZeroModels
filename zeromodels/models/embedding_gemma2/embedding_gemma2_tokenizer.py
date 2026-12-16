import keras

from zeromodels.base import BaseTokenizer


@keras.saving.register_keras_serializable(package="zeromodels")
class EmbeddingGemma2Tokenizer(BaseTokenizer):
    """EmbeddingGemma 2 tokenizer (``tokenizers`` backend).

    Loads the checkpoint's ``tokenizer.json``, whose own rules wrap every sequence as
    ``<bos> ... <eos>`` (both count towards the pooled embedding). ``call`` takes a
    string or a list of strings and returns right-padded
    ``{"input_ids", "attention_mask"}``. Task prefixes such as
    ``"task: search result | query: "`` are part of the text: prepend them yourself.

    Args:
        hf_id: Hub repo holding a ``tokenizer.json``.
        tokenizer_file: Explicit ``tokenizer.json`` path (overrides ``hf_id``).
    """

    def __init__(self, hf_id=None, tokenizer_file=None, **kwargs):
        super().__init__(**kwargs)
        from tokenizers import Tokenizer

        tokenizer_file = self.resolve_tokenizer_json_from_hf(hf_id, tokenizer_file)
        self.hf_id = hf_id
        self.tokenizer_file = tokenizer_file
        self._tok = Tokenizer.from_file(tokenizer_file)
        self.bos_token = "<bos>"
        self.eos_token = "<eos>"
        self.pad_token = "<pad>"
        self.image_token, self.boi_token, self.eoi_token = (
            "<|image|>",
            "<|image>",
            "<image|>",
        )
        self.audio_token, self.boa_token, self.eoa_token = (
            "<|audio|>",
            "<|audio>",
            "<audio|>",
        )
        self.video_token = "<|video|>"
        for name in ("bos", "eos", "pad", "image", "audio", "video"):
            token_id = self._tok.token_to_id(getattr(self, f"{name}_token"))
            setattr(self, f"{name}_token_id", token_id)
        self._tok.enable_padding(pad_id=self.pad_token_id, pad_token=self.pad_token)

    @property
    def vocab_size(self):
        return self._tok.get_vocab_size()

    def encode(self, text):
        return self._tok.encode(text, add_special_tokens=False).ids

    def apply_chat_template(self, messages, add_generation_prompt=False):
        """Flatten a conversation into the text that gets embedded.

        There are no turn markers: system text comes first, then every other message,
        concatenated. Media items become placeholders unless the message's own text
        already contains some.
        """
        del add_generation_prompt
        markers = {
            "image": self.image_token,
            "video": self.video_token,
            "audio": self.audio_token,
        }
        system, rest = "", ""
        for message in messages:
            content = message["content"]
            if isinstance(content, str):
                content = [{"type": "text", "text": content}]
            texts = "".join(i["text"] for i in content if i.get("type") == "text")
            if message["role"] == "system":
                system += texts
            elif any(marker in texts for marker in markers.values()):
                rest += texts
            else:
                for item in content:
                    kind = item.get("type")
                    rest += item["text"] if kind == "text" else markers.get(kind, "")
        return system + rest

    def call(self, inputs):
        return self.encode_batch_to_inputs(inputs, token_type_ids=False)

    def decode(self, ids, skip_special_tokens=True):
        return self._tok.decode(
            self.to_id_list(ids), skip_special_tokens=skip_special_tokens
        )

    def get_config(self):
        config = super().get_config()
        config.update({"hf_id": self.hf_id, "tokenizer_file": self.tokenizer_file})
        return config
