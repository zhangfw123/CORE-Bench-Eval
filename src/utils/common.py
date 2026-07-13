import torch
import logging

from typing import Any, Mapping
from tqdm import tqdm

class TqdmLoggingHandler(logging.Handler):
    def emit(self, record):
        try:
            msg = self.format(record)
            tqdm.write(msg)
            self.flush()
        except Exception:
            self.handleError(record)

def easy_setup_logging(log_level: int = logging.INFO, use_tqdm: bool = True):
    if use_tqdm:
        logging.basicConfig(
            handlers=[TqdmLoggingHandler()],
            format="%(asctime)s - %(levelname)s - %(name)s - %(message)s",
            datefmt="%Y-%m-%d %H:%M:%S",
            level=log_level,
        )
    else:
        logging.basicConfig(
            format="%(asctime)s - %(levelname)s - %(name)s - %(message)s",
            datefmt="%Y-%m-%d %H:%M:%S",
            level=log_level,
        )

def prepare_inputs(data: torch.Tensor | Any, device: torch.device) -> torch.Tensor | Any:
    """
    Prepares one `data` before feeding it to the model, be it a tensor or a nested list/dictionary of tensors.
    """
    if data is None:
        return None
    if isinstance(data, torch.Tensor):
        return data.to(device)

    if isinstance(data, Mapping):
        return type(data)({k: prepare_inputs(v, device) for k, v in data.items()})
    elif isinstance(data, (tuple, list)):
        return type(data)(prepare_inputs(v, device) for v in data)
    return data