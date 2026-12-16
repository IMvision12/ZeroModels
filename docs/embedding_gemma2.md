# EmbeddingGemma 2

<div class="kf-note kf-note--weights">
<b>Weights:</b> load Google's checkpoint with the <code>hf:</code> prefix:
<code>from_weights("hf:google/embeddinggemma-2")</code>. It is converted in process; pass
<code>cache_converted=True</code> to keep the result.
</div>

Google's multimodal embedding model, ported to pure Keras 3. Text, code, images, video and
audio all land in **one 768-dimensional space**, alone or interleaved in a single input, so
a text query can retrieve an image or an audio clip directly.

How it works:

- **Text encoder** (271M parameters): Gemma 4's layers run **bidirectionally**, five
  sliding-window layers to every global one. The window is symmetric: 512 tokens on
  either side.
- **Projection-only Per-Layer Embeddings**: each layer's extra signal is projected from
  the input embeddings, so there is no per-layer token table.
- **Vision and audio towers**: Gemma 4's own, 744M parameters in all with the text
  encoder. Video frames go through the vision tower as images.
- **Embedding**: every token is projected from 512 to 768, then mean-pooled over the
  attention mask and L2-normalized.

Links:

- Checkpoint: [google/embeddinggemma-2](https://huggingface.co/google/embeddinggemma-2) (Apache 2.0)
- Paper: [arXiv:2610.37364](https://arxiv.org/abs/2610.37364)

The first, text-only generation (`google/embeddinggemma-300m`) is a different architecture;
it loads through [Sentence Transformers](sentence_transformer.md#embeddinggemma-300m).
See also [gemma4.md](gemma4.md).

## Text embeddings

`EmbeddingGemma2TextModel` reads only the text encoder out of the checkpoint. Use it when
you do not need the other modalities.

```python
from keras import ops

from zeromodels.models.embedding_gemma2 import (
    EmbeddingGemma2TextModel,
    EmbeddingGemma2Tokenizer,
)

repo = "hf:google/embeddinggemma-2"
model = EmbeddingGemma2TextModel.from_weights(repo)
tokenizer = EmbeddingGemma2Tokenizer.from_weights(repo)

query = ["task: search result | query: Which planet is known as the Red Planet?"]
documents = [
    "title: none | text: Mars is often called the Red Planet.",
    "title: none | text: Venus is similar to Earth in size.",
]
query_embedding = model(tokenizer(query))["embeddings"]
document_embeddings = model(tokenizer(documents))["embeddings"]
print(ops.matmul(query_embedding, ops.transpose(document_embeddings)))
```

### Task prefixes

The checkpoint was trained with a prefix on every text. ZeroModels does not add it for you:
make it part of the string.

| Task | Query | Document |
|---|---|---|
| Web / document search | `task: search result \| query: {text}` | `title: {title} \| text: {text}` |
| Question answering | `task: question answering \| query: {text}` | `title: {title} \| text: {text}` |
| Fact checking | `task: fact checking \| query: {text}` | `title: {title} \| text: {text}` |
| Code search | `task: code retrieval \| query: {text}` | `title: {title} \| text: {text}` |
| Classification | `task: classification \| query: {text}` | same as the query |
| Clustering | `task: clustering \| query: {text}` | same as the query |
| Sentence similarity | `task: sentence similarity \| query: {text}` | same as the query |

Write `title: none` for a document without a title.

### Shorter embeddings

Embeddings can be cut to 512, 256 or 128 dimensions (Matryoshka). Keep the first
dimensions and normalize again:

```python
import keras

short = keras.utils.normalize(ops.convert_to_numpy(embeddings)[:, :256])
```

## Images, video and audio

`EmbeddingGemma2Processor` turns any mix of inputs into model inputs. Without `text`, each
item becomes one embedding:

```python
from zeromodels.models.embedding_gemma2 import (
    EmbeddingGemma2Model,
    EmbeddingGemma2Processor,
)

repo = "hf:google/embeddinggemma-2"
model = EmbeddingGemma2Model.from_weights(repo)
processor = EmbeddingGemma2Processor.from_weights(repo)

images = model(processor(images=["cat.jpg", "car.jpg"]))["embeddings"]  # (2, 768)
audio = model(processor(audio=["rain.wav"]))["embeddings"]  # (1, 768)
video = model(processor(videos=["clip.mp4"]))["embeddings"]  # (1, 768)
text = model(processor(text=["task: search result | query: a sleeping cat"]))[
    "embeddings"
]
```

To combine modalities in one embedding, mark where each item goes with `<|image|>`,
`<|video|>` or `<|audio|>`. Media are flat lists over the whole batch, in marker order:

```python
inputs = processor(
    text=["Red running shoes <|image|>", "Front <|image|> and back <|image|>"],
    images=["shoes.jpg", "front.jpg", "back.jpg"],
)
embeddings = model(inputs)["embeddings"]  # (2, 768)
```

Nested lists do the same without text (`images=[["front.jpg", "back.jpg"]]` is one
embedding), and `conversation=` accepts chat messages. The messages are concatenated;
there are no role markers.

| Input | Accepted | Processing |
|---|---|---|
| Image | path, URL, PIL image, array | aspect ratio kept, up to 280 tokens |
| Video | path, URL, list of frames, `(frames, H, W, 3)` array | 1 frame per second, at most 32 frames, up to 140 tokens each |
| Audio | path or mono array, **16 kHz** | first 30 seconds, 25 tokens per second |

Decoding a video file needs `av`, and an audio file `soundfile`. Already-decoded frames
have no frame rate, so all of them are used, up to 32.

The model was trained with a context of 8K tokens.

## Precision

Weights load in **bfloat16**, the checkpoint's own type. Pass `load_dtype="float32"` for full
precision. Do not use float16: activations overflow its range. `embeddings` are always
returned in float32.

## API

### `EmbeddingGemma2Model`

| Arg | Default | Meaning |
|---|---|---|
| `text_config` | `None` | dict of `EmbeddingGemma2TextModel` constructor args |
| `vision_config` | `None` | Gemma 4 vision tower settings; `None` leaves the tower out |
| `audio_config` | `None` | Gemma 4 audio tower settings; `None` leaves the tower out |
| `image_token_id` | `258880` | placeholder id filled with image tokens |
| `video_token_id` | `258884` | placeholder id filled with video tokens |
| `audio_token_id` | `258881` | placeholder id filled with audio tokens |
| `pad_token_id` | `0` | id embedded in the placeholder slots before they are filled |

`input_ids` and `attention_mask` are required. All media inputs are optional, so one model
handles text-only and mixed batches: `pixel_values` + `pixel_position_ids`,
`pixel_values_videos` + `video_position_ids`, `input_features` + `input_features_mask`.

Returns `embeddings` `(batch, 768)` and `last_hidden_state` `(batch, seq, 768)`.

To save memory, drop a tower you do not need while loading:

```python
model = EmbeddingGemma2Model.from_weights(
    "hf:google/embeddinggemma-2", audio_config=None
)
```

### `EmbeddingGemma2TextModel`

The text encoder alone, with the same two outputs.

| Arg | Default | Meaning |
|---|---|---|
| `embed_dim` / `mlp_dim` | `512` / `2048` | encoder and MLP widths |
| `num_layers` / `num_heads` | `24` / `4` | depth and query heads |
| `head_dim` / `num_kv_heads` | `256` / `2` | sliding-layer attention |
| `global_head_dim` / `num_global_kv_heads` | `512` / `1` | global-layer attention |
| `hidden_size_per_layer_input` | `512` | Per-Layer Embedding width |
| `embedding_dim` | `768` | output width |
| `sliding_window` | `512` | attention radius of the sliding layers, inclusive |
| `layer_types` | `None` | explicit schedule; by default every 6th layer is global |

### `EmbeddingGemma2VideoProcessor`

`max_soft_tokens=140`, `fps=1`, `max_frames=32`. Pass a configured one to the processor:

```python
processor = EmbeddingGemma2Processor.from_weights(
    repo, video_processor=EmbeddingGemma2VideoProcessor(fps=2, max_frames=64)
)
```

## Auto classes

```python
from zeromodels import AutoZModel, AutoZMProcessor

model = AutoZModel.from_weights("hf:google/embeddinggemma-2")  # EmbeddingGemma2Model
processor = AutoZMProcessor.from_weights("hf:google/embeddinggemma-2")
```

`AutoZMTextModel` returns `EmbeddingGemma2TextModel`.

## Lower memory

Load in int8 to roughly halve the memory of the bf16 weights. See
[quantization.md](quantization.md):

```python
model = EmbeddingGemma2Model.from_weights(
    "hf:google/embeddinggemma-2", quantization="int8"
)
```
