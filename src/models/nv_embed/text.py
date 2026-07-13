from typing import Sequence
import torch
import torch.nn.functional as F
from transformers import AutoModel

from ..my_mteb_emb_model import register_model_type


class NVEmbedEmbedder(torch.nn.Module):
    MODEL_TYPES = ['nv_embed']

    def __init__(
        self,
        model_name_or_path: str,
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
        self.do_norm = do_norm
        self.truncate_dim = truncate_dim or 0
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
        max_length: int = 4096,
        is_query: bool = True,
        device: str | torch.device | None = None,
        **kwargs,
    ) -> torch.Tensor:
        if not self.placed:
            self.place_on_device(0)

        texts = [t for t in texts if t is not None]

        if isinstance(instruction, list):
            instruction = instruction[0] if instruction else ''
        instruction = instruction or ''

        embeddings = self.base_model.encode(
            texts,
            instruction=instruction,
            max_length=max_length,
        )

        if not isinstance(embeddings, torch.Tensor):
            embeddings = torch.tensor(embeddings)
        embeddings = embeddings.float()

        if self.truncate_dim > 0:
            embeddings = embeddings[:, :self.truncate_dim]
        if self.do_norm:
            embeddings = F.normalize(embeddings, p=2, dim=1)
        return embeddings


@register_model_type('nv_embed', ['text'])
def load(model_name_or_path: str, **kwargs):
    kwargs.pop('max_length', None)
    kwargs.pop('pooler_type', None)
    kwargs.pop('add_eos_id', None)
    kwargs.pop('add_eos_token', None)
    kwargs.pop('instruction_template', None)
    kwargs.pop('padding_side', None)

    do_norm = kwargs.pop('do_norm', True)
    truncate_dim = kwargs.pop('truncate_dim', 0)

    embedder = NVEmbedEmbedder(
        model_name_or_path=model_name_or_path,
        do_norm=do_norm,
        truncate_dim=truncate_dim,
        **kwargs,
    )
    return embedder, None
