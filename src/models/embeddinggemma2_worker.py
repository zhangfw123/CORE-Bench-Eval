"""Text-only EmbeddingGemma 2 inference in the Sentence Transformers environment."""

import json
import os
import sys

import numpy as np
import torch
from sentence_transformers import SentenceTransformer


def load_encoder(model_name, precision, revision=None):
    if precision not in {"auto", "bf16", "fp32"}:
        raise ValueError("EmbeddingGemma 2 supports auto, bf16 and fp32 precision")
    bf16 = torch.cuda.is_available() and torch.cuda.is_bf16_supported()
    if precision == "bf16" and not bf16:
        raise ValueError("Use auto or fp32 on devices without BF16 support")
    dtype = torch.bfloat16 if bf16 and precision != "fp32" else torch.float32
    model = SentenceTransformer(
        model_name,
        revision=revision,
        config_kwargs={"vision_config": None, "audio_config": None},
        model_kwargs={"torch_dtype": dtype},
    )
    model.max_seq_length = 8192
    if model.prompts.get("CodeRetrieval") != "task: code retrieval | query: " or (
        model.prompts.get("Document") != "title: none | text: "
    ):
        raise ValueError("Expected the official EmbeddingGemma 2 code and document prompts")
    return model


MEDIA_TOKENS = ("<|image|>", "<|audio|>", "<|video|>")


def _encode(model, texts, prompt_name, batch_size, pool):
    return model.encode(
        texts,
        prompt_name=prompt_name,
        batch_size=batch_size,
        show_progress_bar=False,
        convert_to_tensor=True,
        pool=pool,
    ).float()


@torch.inference_mode()
def _encode_literal(model, text):
    # Use the same checkpoint, pooling and normalization with text-only tokenization.
    model.eval()
    batch = model.tokenizer(
        [text],
        split_special_tokens=True,
        truncation=True,
        max_length=model.max_seq_length,
        return_tensors="pt",
    )
    return model(batch.to(model.device))["sentence_embedding"][0].float().cpu()


def encode(model, texts, query, batch_size, pool=None):
    prompt_name = "CodeRetrieval" if query else "Document"
    # MTEB can supply titles. Apply the full template once for a mixed/titled batch.
    if not query and any(title for title, _ in texts):
        texts = [f"title: {title or 'none'} | text: {text}" for title, text in texts]
        prompt_name = None
    elif not query:
        texts = [text for _, text in texts]

    # Source files can contain literal media placeholders. The multimodal processor
    # would demand a corresponding image, audio clip or video before tokenization.
    literal = [i for i, text in enumerate(texts) if any(token in text for token in MEDIA_TOKENS)]
    if literal:
        vectors = torch.empty((len(texts), 768), dtype=torch.float32)
        media_rows = set(literal)
        regular = [i for i in range(len(texts)) if i not in media_rows]
        if regular:
            vectors[regular] = _encode(model, [texts[i] for i in regular], prompt_name, batch_size, pool).cpu()
        prefix = model.prompts[prompt_name] if prompt_name else ""
        for i in literal:
            vectors[i] = _encode_literal(model, prefix + texts[i])
    else:
        vectors = _encode(model, texts, prompt_name, batch_size, pool)
    vectors = torch.nn.functional.normalize(vectors, dim=-1).cpu().numpy()
    if vectors.shape != (len(texts), 768) or not np.isfinite(vectors).all() or not vectors.any(axis=1).all():
        raise ValueError("Invalid EmbeddingGemma 2 output")
    return vectors


def serve(output):
    model = load_encoder(**json.loads(sys.stdin.buffer.readline()))
    pool = model.start_multi_process_pool() if torch.cuda.device_count() > 1 else None
    try:
        output.write(b"ready\n")
        output.flush()
        for request in sys.stdin.buffer:
            vectors = encode(model, pool=pool, **json.loads(request))
            output.write(np.ascontiguousarray(vectors, dtype=np.float32).data)
            output.flush()
    finally:
        if pool is not None:
            model.stop_multi_process_pool(pool)


if __name__ == "__main__":
    # Reserve stdout for the binary NumPy stream. Send library diagnostics to stderr.
    with os.fdopen(os.dup(sys.stdout.fileno()), "wb") as stream:
        os.dup2(sys.stderr.fileno(), sys.stdout.fileno())
        serve(stream)
