import os
import math
import queue
import torch
import logging
import inspect
import numpy as np

from PIL import Image
from typing import Sequence, Callable, Any, List
from torch.utils.data import DataLoader

import mteb
from mteb.model_meta import ModelMeta
from mteb.models.wrapper import Wrapper
from mteb.encoder_interface import PromptType

from .multiprocessing_utils import mp_model_init, mp_model_start, mp_model_stop, get_fused_embeddings
from ..utils.common import prepare_inputs
import json

# logger = logging.getLogger(__name__)
logger = logging.getLogger('run_mteb.py')

# `_model_type` needs to implement `embed(batch, max_length, instruction, is_query, device)`.
# dict[str, tuple[list[str], Callable]]
MODEL_TYPE_REGISTRY = {}


def register_model_type(model_type: str, modalities: list[str]):
    global MODEL_TYPE_REGISTRY

    def wrapper(func):
        MODEL_TYPE_REGISTRY[model_type] = (modalities, func)
        return func
    return wrapper


str_to_dtype = {
    'float32': torch.float32,
    'float': torch.float,
    'float64': torch.float64,
    'double': torch.double,
    'float16': torch.float16,
    'fp16': torch.float16,
    'half': torch.half,
    'uint8': torch.uint8,
    'int8': torch.int8,
    'int16': torch.int16,
    'short': torch.short,
    'int32': torch.int32,
    'int': torch.int,
    'int64': torch.int64,
    'long': torch.long,
    'bool': torch.bool,
    'complex64': torch.complex64,
    'cfloat': torch.cfloat,
    'complex128': torch.complex128,
    'cdouble': torch.cdouble,
    'bfloat16': torch.bfloat16,
    'bf16': torch.bfloat16
}


class CustomEmbedder(torch.nn.Module):
    def __init__(
        self,
        model_type: str,
        model_name_or_path: str,
        pooler_type: str = 'last',
        do_norm: bool = True,
        truncate_dim: int = 0,
        dtype: torch.dtype | str = torch.float32,
        **kwargs,
    ):
        super().__init__()
        assert model_type in MODEL_TYPE_REGISTRY, f"Unrecognized model_type: '{model_type}', supported: {list(MODEL_TYPE_REGISTRY.keys())}"
        self.modalities = MODEL_TYPE_REGISTRY[model_type][0]
        self.base_model, self.processor = MODEL_TYPE_REGISTRY[model_type][1](
            model_name_or_path, **kwargs
        )
        # kwargs: padding_side, add_eos_id, max_pixels, min_pixels

        # C2LLM: force output_hidden_states on the inner Qwen2Model config so hidden states
        # are always returned regardless of how forward() is called. This must be done at
        # init time so that worker processes that reload the model also get the right config.
        if hasattr(self.base_model, 'plm_model') and hasattr(self.base_model.plm_model, 'model'):
            self.base_model.plm_model.config.output_hidden_states = True

        self.pooler_type = pooler_type
        self.do_norm = do_norm
        self.truncate_dim = truncate_dim
        self.dtype = str_to_dtype[dtype] if isinstance(dtype, str) else dtype
        self.device = 'cpu'

        if self.processor is not None:
            # processor=None means the base_model manages dtype internally (e.g. jina_v4)
            self.base_model.to(dtype=self.dtype)
        # share_memory regardless of processor so multi-GPU workers share weights
        # instead of each worker reloading the model from disk
        try:
            self.base_model.share_memory()
        except Exception:
            pass
        total_params = sum(p.numel() for p in self.base_model.parameters())
        print(f"Total Parameter Size: {total_params:,}")
        print(f"~{total_params / 1e6:.2f}M" if total_params < 1e9 else f"~{total_params / 1e9:.2f}B")

        if pooler_type == 'first':
            self.pooling = self._pooling_first
        elif pooler_type == 'last':
            self.pooling = self._pooling_last
        elif pooler_type == 'mean':
            self.pooling = self._pooling_mean
        # elif pooler_type == 'weightedmean':
        #     self.pooling = self._pooling_weightedmean
        else:
            ValueError(f"Wrong pooler : {self.pooler_type}")
        self.placed = False
        self.available_gpus = [i for i in range(torch.cuda.device_count())]

    @property
    def num_available_gpus(self) -> int:
        return len(self.available_gpus)

    def place_on_device(self, index: int) -> None:
        if self.num_available_gpus > 0:
            if index >= self.num_available_gpus:
                raise ValueError(f"Index {index} is out of range.")
            else:
                self.device = f'cuda:{self.available_gpus[index]}'
                self.base_model = self.base_model.to(self.device)
                logging.info(f"Moving model to {self.device}.")
        else:
            logging.warning("No GPU available, using CPU.")

        self.placed = True

    def get_modalities(self) -> list[str]:
        return self.modalities

    def process(self, *args, **kwargs) -> torch.Tensor:
        return self.embed(*args, **kwargs)

    def embed(
        self,
        instruction: str | Sequence[str | None] | None = None,
        max_length: int = 512, is_query: bool = True,
        device: str | torch.device | None = None,  # for compatible reason
        **kwargs,
        # texts: Sequence[str | None],
        # images: Sequence[str | Image.Image | None],
        # vedios: Sequence,
        # audios: Sequence,
    ) -> torch.Tensor:

        if not self.placed:
            self.place_on_device(0)

        # When processor is None the base_model handles everything itself.
        if self.processor is None:
            return self.base_model.embed(
                instruction=instruction, max_length=max_length, is_query=is_query,
                device=device, **kwargs
            )

        num_instances = 0
        for modality in self.modalities:
            if f'{modality}s' in kwargs:
                num_instances = len(kwargs[f'{modality}s'])
                break

        input_dict = {
            f'{modality}s': kwargs.pop(f'{modality}s', [None] * num_instances)
            for modality in self.modalities
        }
        assert all([num_instances == len(input_dict[f'{modality}s']) for modality in self.modalities]), \
            f"The number of instances for each modality should be the same, but got:\n" + \
            "\n".join([f"{modality}: {len(input_dict[f'{modality}s'])}" for modality in self.modalities])

        if instruction is None or isinstance(instruction, str):
            instruction = [instruction] * num_instances

        inputs = self.processor(
            instruction=instruction, max_length=max_length, is_query=is_query,
            **input_dict, **kwargs
        )
        # inputs = prepare_inputs(inputs, self.device)
        embeddings = self.forward(**inputs)
        return embeddings

    def forward(
        self,
        attention_mask: torch.Tensor,
        **kwargs
    ) -> torch.Tensor:

        if not self.placed:
            self.place_on_device(0)

        # C2LLM wraps AutoModelForCausalLM; in transformers>=4.5x, output_hidden_states is
        # treated as a generation flag and ignored on the CausalLM wrapper. Call the inner
        # Qwen2Model directly (output_hidden_states=True is forced on the config at init).
        if hasattr(self.base_model, 'plm_model') and hasattr(self.base_model.plm_model, 'model'):
            inner_model = self.base_model.plm_model.model
            inputs = prepare_inputs(
                {'input_ids': kwargs['input_ids'], 'attention_mask': attention_mask},
                self.device,
            )
            pma_dtype = next(self.base_model.mha_pma_disc.parameters()).dtype
            with torch.no_grad():
                inner_out = inner_model(**inputs)
            keep_layer = self.base_model.keep_max_layer
            # hidden_states may be fp32 even when model weights are fp16/bf16;
            # cast both hidden and attention_mask to PMA weight dtype before calling get_sentence_embedding
            hidden = inner_out.hidden_states[keep_layer].to(dtype=pma_dtype)
            attn_mask = inputs['attention_mask'].to(dtype=pma_dtype)
            embeddings = self.base_model.get_sentence_embedding(
                self.base_model.embedding_method, hidden, 'disc', attn_mask
            )
            if self.truncate_dim > 0:
                embeddings = embeddings[:, :self.truncate_dim]
            if self.do_norm:
                embeddings = torch.nn.functional.normalize(embeddings, p=2, dim=1)
            return embeddings

        supported_params = inspect.signature(self.base_model.forward).parameters
        inputs = {
            k: v for k, v in {'attention_mask': attention_mask, 'return_dict': True, **kwargs}.items()
            if k in supported_params
        }
        if 'use_cache' in supported_params:
            inputs['use_cache'] = False
        inputs = prepare_inputs(inputs, self.device)
        # Encode inputs into neural representations by the give model.
        output = self.base_model(**inputs)
        pooling_mask = inputs["attention_mask"]
        if isinstance(output, dict) and 'sentence_embedding' in output:
            embeddings = output['sentence_embedding']
            if self.truncate_dim > 0:
                embeddings = embeddings[:, :self.truncate_dim]
            if self.do_norm:
                embeddings = torch.nn.functional.normalize(embeddings, p=2, dim=1)
            return embeddings
        elif hasattr(output, 'last_hidden_state'):
            embeddings = self.pooling(output.last_hidden_state, pooling_mask)
        elif hasattr(output, 'hidden_states'):
            embeddings = self.pooling(output.hidden_states[-1], pooling_mask)
        else:
            embeddings = self.pooling(output, pooling_mask)
        if self.truncate_dim > 0:
            embeddings = embeddings[:, :self.truncate_dim]
        if self.do_norm:
            embeddings = torch.nn.functional.normalize(embeddings, p=2, dim=1)
        return embeddings

    @staticmethod
    def _pooling_first(hidden_state: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        def _first_one_position(_tensor: torch.Tensor) -> torch.Tensor:
            return _tensor.argmax(dim=1)

        assert attention_mask.ndim == 2, f"Unexpected {attention_mask.ndim=}"
        row = torch.arange(hidden_state.shape[0], device=hidden_state.device)
        col = _first_one_position(attention_mask)
        return hidden_state[row, col]

    @staticmethod
    def _pooling_last(hidden_state: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        mask = attention_mask
        left_padding = (mask[:, -1].sum() == mask.shape[0])
        if left_padding:
            return hidden_state[:, -1]
        else:
            sequence_lengths = mask.sum(dim=1) - 1
            batch_size = hidden_state.shape[0]
            return hidden_state[torch.arange(batch_size, device=hidden_state.device), sequence_lengths]

    @staticmethod
    def _pooling_mean(hidden_state: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        assert attention_mask.ndim == 2, f"Unexpected {attention_mask.ndim=}"
        attention_mask = attention_mask.float()
        lengths = attention_mask.sum(1)
        pooled_output = torch.einsum('bsh,bs,b->bh', (hidden_state.float(), attention_mask, 1 / lengths))
        return pooled_output


class MyMtebModel(Wrapper):
    def __init__(
        self,
        model: str,
        model_type: str = 'qwen3',
        max_length: int = 1024,
        max_query_length: int | None = None,
        max_doc_length: int | None = None,
        use_instruction: bool = True,
        instruction_template: str | Callable[[str, str], str] | None = None,
        instruction_dict_path=None,
        device: str | torch.device = 'cuda' if torch.cuda.is_available() else 'cpu',
        precision: str = 'fp32',
        mp_qsize: int = 4,
        **kwargs,
    ) -> None:
        self.model_name_or_path = model
        self.model_type = model_type
        self.init_kwargs = kwargs
        print('init kwargs', self.init_kwargs)
        self.model = CustomEmbedder(
            model_type=self.model_type,
            model_name_or_path=self.model_name_or_path,
            instruction_template=instruction_template,
            **self.init_kwargs,
        )
        self.modalities = self.model.get_modalities()
        print("instruction_template", instruction_template)
        self.max_query_length = max_query_length or max_length
        self.max_doc_length = max_doc_length or max_length

        self.use_instruction = use_instruction
        self.instruction_template = instruction_template

        self.amp_dtype = None

        if precision == 'fp16':
            self.model.half()
        elif precision == 'bf16':
            self.model.bfloat16()
        elif precision.startswith('amp_'):
            self.amp_dtype = torch.float16 if precision.endswith('fp16') else torch.bfloat16

        assert isinstance(device, str) or isinstance(device, torch.device), f'Invalid device: {device}'
        self.device = torch.device(device) if isinstance(device, str) else device
        if self.device.type != 'cpu':
            mp_model_init(self, amp_dtype=self.amp_dtype, mp_qsize=mp_qsize)
            self.started = False
        else:
            self._input_queues = list()
            self._output_queues = list()
            self._workers = list()
            self.model.available_gpus = []

        self.set_model_meta_data()
        if instruction_dict_path is not None:
            instruction_dict_path = instruction_dict_path
            with open(instruction_dict_path) as f:
                self.instruction_dict = json.load(f)

    def format_instruction(self, instruction, prompt_type):
        if instruction is not None and len(instruction.strip()) > 0:
            instruction = self.instruction_template.format(instruction)
            return instruction
        return ""

    def get_instruction(self, task_name, prompt_type):
        sym_task = False
        if task_name in self.instruction_dict:
            instruction = self.instruction_dict[task_name]
            if isinstance(instruction, dict):
                instruction = instruction.get(prompt_type, "")
                sym_task = True
        else:
            instruction = super().get_instruction(task_name, prompt_type)
        task_type = mteb.get_tasks(tasks=[task_name])[0].metadata.type
        if 'Retrieval' in task_type and not sym_task and prompt_type != 'query':
            return ""
        if task_type in ["STS", "PairClassification"]:
            return "Retrieve semantically similar text"
        if task_type in "Bitext Mining":
            return "Retrieve parallel sentences"
        if 'Retrieval' in task_type and prompt_type == 'query' and instruction is None:
            instruction = "Retrieval relevant passage for the given query."
        return instruction

    def set_model_meta_data(self):
        model_name = self.model_name_or_path
        if model_name.endswith('/'):
            model_name = model_name[:-1]
        model_name = '/'.join(model_name.split('/')[-2:])
        embed_dim = 0
        if hasattr(self.model.base_model, 'config') and hasattr(self.model.base_model.config, 'hidden_size'):
            embed_dim = self.model.base_model.config.hidden_size
        if self.model.truncate_dim:
            embed_dim = min(embed_dim, self.model.truncate_dim)

        self.mteb_model_meta = ModelMeta(
            name=model_name, revision=self.init_kwargs.get('revision', None), release_date=None, languages=None,
            license=None, open_weights=False, public_training_code=None, public_training_data=False, framework=['PyTorch'], similarity_fn_name='cosine', use_instructions=self.use_instruction, training_datasets=None,
            embed_dim=embed_dim,
            n_parameters=None if not hasattr(self.model.base_model, 'num_parameters') else self.model.base_model.num_parameters(),
            memory_usage_mb=None if not hasattr(self.model.base_model, 'get_memory_footprint') else self.model.base_model.get_memory_footprint() / (1024 * 1024),
            max_tokens=max(self.max_query_length, self.max_doc_length), modalities=self.modalities
        )

    def get_fused_embeddings(
        self,
        texts: list[str] | None = None,
        images: list[Image.Image] | DataLoader | None = None,
        videos: list[List] = None,
        task_name: str | None = None,
        prompt_type: PromptType | None = None,
        instruction=None,
        batch_size: int = 32,
        **kwargs: Any,
    ):

        self.start()
        if not self.use_instruction:
            instruction = None
            logger.info(f'Not using instruction for task: {prompt_type}@{task_name}')
        instruction = self.get_instruction(task_name, prompt_type)

        # elif instruction is None and task_name is not None:
        #    instruction = self.get_instruction(task_name, prompt_type)
        # if self.instruction_template:
        #    instruction = self.format_instruction(instruction, prompt_type)
        # logger.info(f'Using instruction: {instruction} for task: {prompt_type}@{task_name}')
        if instruction is not None:
            print(f"Using instruction: '{instruction}' for task: '{prompt_type}@{task_name}'")
            logger.info(f"Using instruction: '{instruction}' for task: '{prompt_type}@{task_name}'")
        elif self.use_instruction and instruction is None:
            logger.info(f"Not using instruction for task: '{prompt_type}@{task_name}'")
            print(f"Not using instruction for task: '{prompt_type}@{task_name}'")
        max_length = self.max_doc_length if prompt_type == PromptType.passage else self.max_query_length
        return get_fused_embeddings(
            self,
            texts=texts,
            images=images,
            videos=videos,
            task_name=task_name,
            prompt_type=prompt_type,
            instruction=instruction,
            max_length=max_length,
            batch_size=batch_size,
            **kwargs,
        )

    def start(self):
        if self.device.type != 'cpu' and not self.started:
            mp_model_start(self)
            self.started = True

    def stop(self):
        if self.device.type != 'cpu':
            mp_model_stop(self)

    def encode(
        self,
        sentences: Sequence[str],
        *,
        task_name: str,
        prompt_type: PromptType | None = None,
        batch_size: int = 32,
        show_progress_bar: bool = True,
        **kwargs: Any,
    ) -> np.ndarray:
        return self.get_fused_embeddings(
            texts=sentences,
            task_name=task_name,
            prompt_type=prompt_type,
            batch_size=batch_size,
            show_progress_bar=show_progress_bar,
            **kwargs,
        )

    def get_image_embeddings(self, images: list[Image.Image] | DataLoader, **kwargs):
        return self.get_fused_embeddings(images=images, **kwargs)

    def get_text_embeddings(self, texts: list[str], **kwargs):
        return self.get_fused_embeddings(texts=texts, **kwargs)
