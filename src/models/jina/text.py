from typing import Sequence
import torch
from transformers import AutoModel

from ..my_mteb_emb_model import register_model_type


class JinaV4Embedder(torch.nn.Module):
    """Wrapper around JinaEmbeddingsV4Model that delegates to encode_text."""

    MODEL_TYPES = ['jina_v4']

    def __init__(
        self,
        model_name_or_path: str,
        task: str = 'retrieval',
        do_norm: bool = True,
        truncate_dim: int = 0,
        dtype: torch.dtype = torch.float16,
        **load_kwargs,
    ):
        super().__init__()
        self.base_model = AutoModel.from_pretrained(
            model_name_or_path, torch_dtype=dtype, **load_kwargs
        )
        self.base_model.eval()
        self.task = task
        self.do_norm = do_norm
        self.truncate_dim = truncate_dim or None
        self.available_gpus = [i for i in range(torch.cuda.device_count())]
        self.placed = False

    @property
    def num_available_gpus(self) -> int:
        return len(self.available_gpus)

    def place_on_device(self, index: int) -> None:
        if self.num_available_gpus > 0:
            gpu_idx = self.available_gpus[index]
            self.base_model = self.base_model.to(f'cuda:{gpu_idx}')
        self.placed = True

    def get_modalities(self):
        return ['text']

    def embed(
        self,
        texts: Sequence[str | None],
        instruction: str | Sequence[str | None] | None = None,
        max_length: int = 8192,
        is_query: bool = True,
        device: str | torch.device | None = None,
        **kwargs,
    ) -> torch.Tensor:
        if not self.placed:
            self.place_on_device(0)

        texts = [t for t in texts if t is not None]

        # Prepend instruction to each text when provided (query side only)
        if is_query and instruction is not None:
            instructions = [instruction] * len(texts) if isinstance(instruction, str) else instruction
            texts = [
                f"{inst}{text}" if inst else text
                for inst, text in zip(instructions, texts)
            ]

        prompt_name = "query" if is_query else "passage"

        # encode_text handles tokenization, batching, and normalization internally.
        # We set batch_size=len(texts) to let our caller control batching.
        embeddings = self.base_model.encode_text(
            texts=texts,
            task=self.task,
            max_length=max_length,
            batch_size=len(texts),
            prompt_name=prompt_name,
            truncate_dim=self.truncate_dim,
            return_numpy=False,
        )
        # encode_text returns a list when input is a list; stack into tensor
        if isinstance(embeddings, list):
            embeddings = torch.stack(embeddings, dim=0)
        if self.do_norm:
            embeddings = torch.nn.functional.normalize(embeddings.float(), p=2, dim=1)
        return embeddings


@register_model_type('jina_v4', ['text'])
def load(model_name_or_path: str, **kwargs):
    # Strip kwargs that are for our system, not for model loading
    kwargs.pop('max_length', None)
    kwargs.pop('pooler_type', None)
    kwargs.pop('add_eos_id', None)
    kwargs.pop('add_eos_token', None)
    kwargs.pop('instruction_template', None)
    kwargs.pop('padding_side', None)

    do_norm = kwargs.pop('do_norm', True)
    truncate_dim = kwargs.pop('truncate_dim', 0)
    task = kwargs.pop('task', 'retrieval')

    embedder = JinaV4Embedder(
        model_name_or_path=model_name_or_path,
        task=task,
        do_norm=do_norm,
        truncate_dim=truncate_dim,
        **kwargs,
    )
    # Return (model, processor) tuple — processor is None since JinaV4Embedder
    # handles everything in embed() without a separate processor step.
    return embedder, None
