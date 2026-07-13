from typing import Sequence
from transformers import AutoTokenizer, AutoModel

from ..my_mteb_emb_model import register_model_type

class WrapperProcessor:
    def __init__(
        self, model_name_or_path: str,  add_eos_token: bool = True,
        instruction_template: str =  'Instruct: {task_description}\nQuery: {query}', **load_kwargs
    ):
        self.add_eos_token = add_eos_token
        self.processor = AutoTokenizer.from_pretrained(model_name_or_path, **load_kwargs)
        self.processor.padding_side = 'left'
        self.eos_id = self.processor.convert_tokens_to_ids('<|endoftext|>')
        self.instruction_template = instruction_template

    def format_instruction(self, instruction, text):
        if instruction is not None and len(instruction.strip()) > 0:
            instruction = self.instruction_template.format(task_description=instruction, query=text)
            return instruction
        return text

    def __call__(
        self, texts: Sequence[str], instruction: Sequence[str | None], max_length: int = 512,
        is_query: bool = True, instruction_template: str | None = None,
        **kwargs
    ):
        instruction_template = instruction_template or self.instruction_template
        for idx, (text, instruction) in enumerate(zip(texts, instruction)):
            if instruction and is_query:
                texts[idx] = self.format_instruction(instruction, text)
        if self.add_eos_token:
            inputs = self.processor(
                texts, padding=False, truncation=True,
                max_length=max_length, return_token_type_ids=False
            )
            for seq, att in zip(inputs['input_ids'], inputs['attention_mask']):
                seq.append(self.eos_id)
                att.append(1)
            pad_kwargs = dict(padding=True, return_tensors='pt')
            # pad_kwargs.update({k: v for k, v in kwargs.items() if k != 'truncation'})
            inputs = self.processor.pad(inputs, **pad_kwargs)
        else:
            pad_kwargs = dict(padding='max_length', max_length=max_length, return_tensors='pt')
            # pad_kwargs.update(kwargs)
            inputs = self.processor(**pad_kwargs)

        return inputs

@register_model_type('qwen3', ['text'])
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
    print('model init kwargs', kwargs)
    model = AutoModel.from_pretrained(model_name_or_path, **kwargs)
    model.eval()
    processor = WrapperProcessor(model_name_or_path, **processor_kwargs, **kwargs)

    return model, processor

if __name__ == '__main__':
    pass
