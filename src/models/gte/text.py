from typing import Sequence
from transformers import AutoTokenizer, AutoModel
import torch

from ..my_mteb_emb_model import register_model_type


class WrapperProcessor:
    def __init__(
        self, model_name_or_path: str, instruction_template: str = '{query}', **load_kwargs
    ):
        self.tokenizer = AutoTokenizer.from_pretrained(model_name_or_path, **load_kwargs)
        self.encode_kwargs = dict(
            add_special_tokens=True, truncation=True,
            return_token_type_ids=False
        )
        self.pad_kwargs = dict(
            padding=True, return_tensors='pt'
        )
        self.instruction_template = instruction_template

    def __call__(
        self, texts: Sequence[str], instruction: Sequence[str | None], max_length: int = 512,
        instruction_template: str | None = None, **kwargs
    ):
        instruction_template = instruction_template or self.instruction_template

        # Apply instruction template to texts if instructions are provided
        processed_texts = []
        for idx, (instr, text) in enumerate(zip(instruction, texts)):
            if instr:
                processed_texts.append(instruction_template.format(query=text))
            else:
                processed_texts.append(text)

        inputs = self.tokenizer(
            processed_texts, max_length=max_length, **self.encode_kwargs, **self.pad_kwargs
        )

        return inputs


@register_model_type('gte_text', ['text'])
def load(model_name_or_path: str, **kwargs):
    processor_kwargs = {}
    if 'max_length' in kwargs:
        processor_kwargs['max_length'] = kwargs.pop('max_length')
    if 'padding_side' in kwargs:
        processor_kwargs['padding_side'] = kwargs.pop('padding_side')
    if 'add_eos_id' in kwargs:
        processor_kwargs['add_eos_token'] = bool(kwargs.pop('add_eos_id'))
    if 'add_eos_token' in kwargs:
        processor_kwargs['add_eos_token'] = kwargs.pop('add_eos_token')
    if 'instruction_template' in kwargs:
        processor_kwargs['instruction_template'] = kwargs.pop('instruction_template')

    model = AutoModel.from_pretrained(model_name_or_path, **kwargs)
    model.eval()
    processor = WrapperProcessor(model_name_or_path, **processor_kwargs, **kwargs)

    return model, processor