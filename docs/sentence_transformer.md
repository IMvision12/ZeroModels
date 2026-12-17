# Sentence Transformers

<div class="kf-note kf-note--weights">
<b>Weights:</b> Pre-converted Keras weights for all 15 checkpoints are hosted under the
<a href="https://huggingface.co/zeromodels">zeromodels organization</a>. Load one with
<code>from_weights("zeromodels/all-MiniLM-L6-v2")</code>; no conversion is needed.
Original <code>sentence-transformers</code> checkpoints can also be converted on the fly
with the <code>hf:</code> prefix, e.g.
<code>from_weights("hf:sentence-transformers/all-MiniLM-L6-v2")</code>.
The backbone and embedding recipe are read from the checkpoint metadata.
</div>

ZeroModels loads 15 dense sentence-embedding checkpoints (listed under
[Checkpoints](#checkpoints)): 13 from the Sentence Transformers project, and Google's
[EmbeddingGemma 300M](#embeddinggemma-300m) and [EmbeddingGemma 2](#embeddinggemma-2).
It builds a Keras 3 encoder and applies the checkpoint's declared pooling, optional Dense
projection, and optional L2 normalization. Parity has been verified on the Keras Torch backend; TensorFlow and JAX parity have not yet
been checked for all checkpoints. Each EmbeddingGemma model card lists the difference
measured against `transformers` when its weights were converted.

The public API is `zeromodels.sentence_transformers`, separate from the upstream
`sentence_transformers` reference library, and it is exactly two classes:
`ZMSentenceTransformer` and `ZMSentenceTransformerTokenizer`. Hub repos whose
`zm_config.json` or `zm_preprocessor.json` still name the former classes
(`SentenceTransformerModel`, `SentenceTransformer`, `SentenceTransformerTextEmbed`,
`SentenceTransformerTokenizer`) load into these two unchanged.

| | |
|---|---|
| Class | `ZMSentenceTransformer` |
| Tokenizer | `ZMSentenceTransformerTokenizer` |
| Selector | `backbone_type` (one architecture, pluggable encoder) |
| Recipes | `SENTENCE_TRANSFORMER_BACKBONES` maps each `backbone_type` to its encoder builder: the `zeromodels.models` MPNet / BERT / RoBERTa / XLM-R encoders, and DistilBERT / ALBERT / Gemma 3 / EmbeddingGemma 2 builders in `sentence_transformer_backbones.py` |
| Hub files | `zm_config.json` + `zm_preprocessor.json` + `tokenizer.json` |

Supported `backbone_type` values: `mpnet`, `bert`, `roberta`, `xlm-roberta`,
`distilbert`, `albert`, `gemma3_text`, `embedding_gemma2`.

## Checkpoints

| Checkpoint | Backbone | Embedding recipe | Dimensions |
|---|---|---|---:|
| [`all-mpnet-base-v2`](https://huggingface.co/zeromodels/all-mpnet-base-v2) | MPNet | Mean pooling → L2 normalization | 768 |
| [`multi-qa-mpnet-base-dot-v1`](https://huggingface.co/zeromodels/multi-qa-mpnet-base-dot-v1) | MPNet | CLS pooling; dot-product similarity | 768 |
| [`all-distilroberta-v1`](https://huggingface.co/zeromodels/all-distilroberta-v1) | RoBERTa | Mean pooling → L2 normalization | 768 |
| [`all-MiniLM-L12-v2`](https://huggingface.co/zeromodels/all-MiniLM-L12-v2) | BERT | Mean pooling → L2 normalization | 384 |
| [`multi-qa-distilbert-cos-v1`](https://huggingface.co/zeromodels/multi-qa-distilbert-cos-v1) | DistilBERT | Mean pooling → L2 normalization | 768 |
| [`all-MiniLM-L6-v2`](https://huggingface.co/zeromodels/all-MiniLM-L6-v2) | BERT | Mean pooling → L2 normalization | 384 |
| [`multi-qa-MiniLM-L6-cos-v1`](https://huggingface.co/zeromodels/multi-qa-MiniLM-L6-cos-v1) | BERT | Mean pooling → L2 normalization | 384 |
| [`paraphrase-multilingual-mpnet-base-v2`](https://huggingface.co/zeromodels/paraphrase-multilingual-mpnet-base-v2) | XLM-RoBERTa | Mean pooling | 768 |
| [`paraphrase-albert-small-v2`](https://huggingface.co/zeromodels/paraphrase-albert-small-v2) | ALBERT | Mean pooling | 768 |
| [`paraphrase-multilingual-MiniLM-L12-v2`](https://huggingface.co/zeromodels/paraphrase-multilingual-MiniLM-L12-v2) | BERT | Mean pooling | 384 |
| [`paraphrase-MiniLM-L3-v2`](https://huggingface.co/zeromodels/paraphrase-MiniLM-L3-v2) | BERT | Mean pooling | 384 |
| [`distiluse-base-multilingual-cased-v1`](https://huggingface.co/zeromodels/distiluse-base-multilingual-cased-v1) | DistilBERT | Mean pooling → Tanh Dense | 512 |
| [`distiluse-base-multilingual-cased-v2`](https://huggingface.co/zeromodels/distiluse-base-multilingual-cased-v2) | DistilBERT | Mean pooling → Tanh Dense | 512 |
| [`embeddinggemma-300m`](https://huggingface.co/zeromodels/embeddinggemma-300m) | Gemma 3 | Mean pooling → two linear Dense → L2 normalization | 768 |
| [`embeddinggemma-2`](https://huggingface.co/zeromodels/embeddinggemma-2) (text only) | Gemma 4 | Mean pooling → L2 normalization | 768 |

The `paraphrase-multilingual-mpnet-base-v2` name is historical; the checkpoint
actually uses an XLM-RoBERTa backbone.

### EmbeddingGemma 300M

Google's [`embeddinggemma-300m`](https://huggingface.co/google/embeddinggemma-300m) runs
Gemma 3 layers as a bidirectional encoder (`backbone_type="gemma3_text"`), then mean
pooling → two linear Dense layers (768 → 3072 → 768) → L2 normalization. Inputs are limited to 2048 tokens.

The weights are under the [Gemma Terms of Use](https://ai.google.dev/gemma/terms).

```python
from zeromodels.sentence_transformers import (
    ZMSentenceTransformer,
    ZMSentenceTransformerTokenizer,
)

repo = "zeromodels/embeddinggemma-300m"
model = ZMSentenceTransformer.from_weights(repo)
tokenizer = ZMSentenceTransformerTokenizer.from_weights(repo)

query = model.encode(
    ["task: search result | query: Which planet is known as the Red Planet?"],
    tokenizer=tokenizer,
)
documents = model.encode(
    [
        "title: none | text: Mars is often called the Red Planet.",
        "title: none | text: Venus is similar to Earth in size.",
    ],
    tokenizer=tokenizer,
)
print(model.similarity(query, documents))
```

- **Prefixes**: the checkpoint expects one on every text, and `encode()` does not add it.
  Queries take `task: <task> | query: `, documents `title: <title or none> | text: `.
- **Shorter embeddings**: keep the first 512, 256 or 128 dimensions and L2-normalize again.
- **Precision**: loads in float32. Pass `load_dtype="bfloat16"` to halve the memory, but not
  float16: activations overflow it.
- **Original repo**: `hf:google/embeddinggemma-300m` also loads, converted on the fly. It is
  gated: accept the license on its page and set `HF_TOKEN` first.

### EmbeddingGemma 2

Google's [`embeddinggemma-2`](https://huggingface.co/google/embeddinggemma-2) (Apache 2.0)
loads the same way. ZeroModels supports its **text** embeddings only: the hosted weights are
the text encoder, so images, video and audio are not available.

```python
from zeromodels.sentence_transformers import (
    ZMSentenceTransformer,
    ZMSentenceTransformerTokenizer,
)

repo = "zeromodels/embeddinggemma-2"
model = ZMSentenceTransformer.from_weights(repo)
tokenizer = ZMSentenceTransformerTokenizer.from_weights(repo)

query = model.encode(
    ["task: search result | query: Which planet is known as the Red Planet?"],
    tokenizer=tokenizer,
)
documents = model.encode(
    [
        "title: none | text: Mars is often called the Red Planet.",
        "title: none | text: Venus is similar to Earth in size.",
    ],
    tokenizer=tokenizer,
)
print(model.similarity(query, documents))
```

It runs Gemma 4 text layers as a bidirectional encoder
(`backbone_type="embedding_gemma2"`), projects every token to 768 dimensions, then applies
mean pooling → L2 normalization.

- **Prefixes**: the same scheme as the 300M, and again `encode()` does not add them.
  For the first four tasks, prefix queries as below and documents with
  `title: <title or none> | text: `. For the last three, use the same prefix on every text.

  | Task | Prefix |
  |---|---|
  | Web / document search | `task: search result \| query: ` |
  | Question answering | `task: question answering \| query: ` |
  | Fact checking | `task: fact checking \| query: ` |
  | Code search | `task: code retrieval \| query: ` |
  | Classification | `task: classification \| query: ` |
  | Clustering | `task: clustering \| query: ` |
  | Sentence similarity | `task: sentence similarity \| query: ` |

- **Length**: inputs are limited to 8,192 tokens, the length Google supports.
- **Shorter embeddings**: keep the first 512, 256 or 128 dimensions and L2-normalize again.
- **Precision**: loads in bfloat16, the precision of the original weights. Pass
  `load_dtype="float32"` on hardware without native bfloat16, including most CPUs. Do not use
  float16: activations overflow it, which gives NaN or silently worse embeddings.
- **Lower memory**: pass `quantization="int8"` to `from_weights`; see
  [quantization.md](quantization.md).
- **Original repo**: `hf:google/embeddinggemma-2` also loads, converted on the fly. Its
  metadata declares no length limit, so pass `max_seq_len=8192` to the tokenizer yourself.

## Usage

```python
import os

os.environ["KERAS_BACKEND"] = "torch"  # or "jax" / "tensorflow"

from zeromodels.sentence_transformers import (
    ZMSentenceTransformer,
    ZMSentenceTransformerTokenizer,
)

repo = "zeromodels/all-MiniLM-L6-v2"
model = ZMSentenceTransformer.from_weights(repo)
tokenizer = ZMSentenceTransformerTokenizer.from_weights(repo)

embeddings = model.encode(
    ["A man is eating food.", "A man is eating pasta."],
    tokenizer=tokenizer,
)
print(embeddings.shape)  # (2, 384)
print(model.similarity(embeddings[:1], embeddings[1:]))
```

`model(tokenizer(texts))` returns `embeddings` and `token_embeddings` tensors.
`encode()` batches raw strings and returns a NumPy array. Use the same repo for
the model and tokenizer. `model.similarity()` uses the checkpoint's declared
cosine or dot-product scoring function.

## Auto loading

The same ZeroModels-hosted repositories work with the Auto API:

```python
from zeromodels import AutoZModel, AutoZMTokenizer

repo = "zeromodels/all-MiniLM-L6-v2"
model = AutoZModel.from_weights(repo)  # ZMSentenceTransformer
tokenizer = AutoZMTokenizer.from_weights(repo)  # ZMSentenceTransformerTokenizer
```

Detection uses `model_type: "sentence_transformer"` in `zm_config.json`, so this
works for all 15 hosted checkpoints and compatible fine-tunes. The model's full
embedding recipe and the tokenizer's checkpoint-specific settings are preserved.
`AutoZMTextEmbed` resolves the same repositories to the same class.

`hf:google/embeddinggemma-2` loads through these Auto classes too. Other upstream `hf:`
repos need the concrete classes: their root `model_type` describes the backbone, not the
sentence-embedding task.

## Tokenizer preprocessing metadata

Each checkpoint uses its own `tokenizer.json` for the vocabulary, normalization,
token splitting, and special-token insertion. Optional `zm_preprocessor.json`
records the surrounding official configuration in two separate blocks:

```json
{
  "library_name": "zeromodels",
  "preprocessor_module": "zeromodels.sentence_transformers",
  "preprocessor_class": "ZMSentenceTransformerTokenizer",
  "tokenizer_file": "tokenizer.json",
  "backbone_type": "bert",
  "tokenizer_config": {
    "do_lower_case": true,
    "model_max_length": 512,
    "cls_token": "[CLS]",
    "sep_token": "[SEP]",
    "pad_token": "[PAD]"
  },
  "sentence_transformer_config": {
    "max_seq_length": 256,
    "do_lower_case": false
  }
}
```

This abbreviated example represents `all-MiniLM-L6-v2`. The tokenizer's own
lowercasing is already encoded in `tokenizer.json`; the Sentence Transformers
flag requests an additional normalization step only when true. The effective
sequence limit is 256, including special tokens. Padding and truncation sides
come from `tokenizer_config`, defaulting to right; batches pad to their longest
sequence and pairs use longest-first truncation.

Both metadata and tokenizer assets load from one resolved Hub commit, available
as `tokenizer.source_revision`. Pass `revision=` to select a particular snapshot.
An explicit `max_seq_len=` overrides the stored limit. Legacy repos without
`zm_preprocessor.json` continue to read the backbone and sequence limit from
`zm_config.json`, including its nested `text_config` form.

`write_zm_preprocessor(directory, tokenizer, variant)` exports a portable recipe
referencing `tokenizer.json` in the same repo, rather than a local cache path.
New exports set both `model_module` in `zm_config.json` and `preprocessor_module`
in `zm_preprocessor.json` to `zeromodels.sentence_transformers`.
Text preprocessing uses the `tokenizers` library; `transformers` is not needed
to load these converted checkpoints.

## Original Sentence Transformers checkpoints

To load directly from an original Sentence Transformers repo instead, use the
`hf:` prefix for both components and pass the model's resolved revision to the
tokenizer:

```python
upstream = "hf:sentence-transformers/all-MiniLM-L6-v2"
model = ZMSentenceTransformer.from_weights(upstream)
tokenizer = ZMSentenceTransformerTokenizer.from_weights(
    upstream, revision=model.source_revision
)
```

An explicit commit SHA can be supplied as `revision=` to pin the upstream
snapshot.

Module metadata is read in both formats: the original one, and the one written since
sentence-transformers 5.4 (new module paths in `modules.json`, a single `pooling_mode` in
the pooling config).

The tokenizer's sequence limit is `max_seq_length` from `sentence_bert_config.json` when
declared, then the tokenizer's own `model_max_length`, then 384. The EmbeddingGemma
backbones fall back to the model's `max_position_embeddings` instead of 384.

Unsupported upstream module types, combinations, or pooling modes raise a
`ValueError` rather than silently changing the embedding recipe. Cross-encoders,
sparse encoders, and multi-vector encoders are separate tasks and are not
supported by this model.

## Parity check

The optional `sentence-transformers` dependency is needed only for comparison
against the original implementation. After the Usage example above, compare
the published ZeroModels weights with the matching original checkpoint:

```python
import numpy as np
from sentence_transformers import SentenceTransformer as ReferenceSentenceTransformer

texts = ["A man is eating food.", "A man is eating pasta."]
reference = ReferenceSentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")
expected = reference.encode(texts, normalize_embeddings=False)
actual = model.encode(texts, tokenizer=tokenizer)
print("Maximum absolute difference:", np.max(np.abs(actual - expected)))
```

Use matching checkpoint names from the [Checkpoints](#checkpoints) table, compare in float32, and
record Hub commit SHAs for reproducible results. This downloads original
weights for comparison; it does not convert or publish a new checkpoint.
