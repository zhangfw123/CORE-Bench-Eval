import os
import math
import queue
import torch
import logging

from PIL import Image
from tqdm import tqdm
from typing import Any
from mteb.encoder_interface import PromptType
from torch.utils.data import DataLoader
from contextlib import nullcontext
from torch.utils.data._utils.worker import ManagerWatchdog

logger = logging.getLogger(__name__)

def _encode_loop(
    model_or_init_args,
    input_queue,
    output_queue,
    device_idx: int,
    qsize: int = 4,
    amp_dtype=None
):
    device = torch.device(f'cuda:{device_idx}')
    # If model_or_init_args is a dict, reconstruct the model inside the worker
    # process to avoid pickling issues with trust_remote_code custom classes.
    if isinstance(model_or_init_args, dict):
        from .my_mteb_emb_model import CustomEmbedder
        init_args = model_or_init_args
        model_type = init_args['model_type']
        model_name_or_path = init_args['model_name_or_path']
        kwargs = init_args['kwargs']
        dtype = init_args.get('dtype')
        model = CustomEmbedder(model_type=model_type, model_name_or_path=model_name_or_path, **kwargs)
        if dtype is not None:
            model = model.to(dtype=dtype)
        model.eval()
    else:
        model = model_or_init_args
    if hasattr(model, 'place_on_device'):
        model.place_on_device(device_idx)
    else:
        model = model.to(device)
    watchdog = ManagerWatchdog()
    keep_queue = queue.Queue(qsize + 1)

    with torch.inference_mode():
        with torch.autocast(
            device_type='cuda', dtype=amp_dtype
        ) if amp_dtype is not None else nullcontext():
            while watchdog.is_alive():
                r = input_queue.get()
                if r is None:
                    break

                n, inputs = r
                embeddings = model.embed(**inputs, device=device)
                output_queue.put((n, embeddings))
                if keep_queue.full():
                    i = keep_queue.get()
                    del i
                keep_queue.put(embeddings)
                del r, n, inputs

    while not keep_queue.empty():
        i = keep_queue.get()
        del i
    del model, watchdog
    return

def mp_model_init(self, amp_dtype=None, mp_qsize=4):
    self.amp_dtype = amp_dtype
    self.mp_qsize = mp_qsize
    n_gpu = torch.cuda.device_count()
    self.world_size = n_gpu
    assert n_gpu > 0, 'woho, no no no!'
    logger.info(f"We have {n_gpu=}, good.")
    self._input_queues = list()
    self._output_queues = list()
    self._workers = list()

def mp_model_start(self):
    logger.warning(f"Starting {self.world_size} worker processes.")
    mp_ctx = torch.multiprocessing.get_context('spawn')
    self._input_queues = [mp_ctx.Queue(self.mp_qsize) for _ in range(self.world_size)]
    self._output_queues = [mp_ctx.Queue(self.mp_qsize) for _ in range(self.world_size)]
    self._workers = list()

    # Try to share memory (requires the model to be picklable).
    # If pickling fails (e.g. trust_remote_code custom classes), fall back to
    # passing constructor args so each worker rebuilds the model itself.
    # In that case we only start 1 worker to avoid loading N copies into GPU memory.
    import pickle
    n_workers = self.world_size
    try:
        pickle.dumps(self.model)
        self.model.share_memory()
        model_arg = self.model
    except Exception:
        logger.warning(
            "Model is not picklable (likely a trust_remote_code custom class). "
            "Starting 1 worker that reloads the model from disk to avoid OOM."
        )
        dtype = next(self.model.base_model.parameters()).dtype
        extra_kwargs = {}
        if getattr(self, 'instruction_template', None) is not None:
            extra_kwargs['instruction_template'] = self.instruction_template
        model_arg = {
            'model_type': self.model_type,
            'model_name_or_path': self.model_name_or_path,
            'kwargs': {**self.init_kwargs, **extra_kwargs},
            'dtype': dtype,
        }
        n_workers = 1
        self.world_size = 1  # update so get_fused_embeddings routes to the single worker

    for i, (iq, oq) in enumerate(zip(self._input_queues[:n_workers], self._output_queues[:n_workers])):
        encode_worker = mp_ctx.Process(
            target=_encode_loop, name=f'encode_{i}', args=(
                model_arg, iq, oq, i, self.mp_qsize, self.amp_dtype
            )
        )
        encode_worker.start()
        self._workers.append(encode_worker)
        logger.warning(f"GPU {i} worker initiated.")

def mp_model_stop(self):
    for input_queue, worker in zip(self._input_queues, self._workers):
        if worker.is_alive():
            try:
                input_queue.put(None, timeout=1)
            except queue.Full:
                worker.terminate()

    for worker in self._workers:
        worker.join(timeout=5)
        if worker.is_alive():
            worker.terminate()
            worker.join(timeout=5)
        worker.close()

    for queues in (self._input_queues, self._output_queues):
        for process_queue in queues:
            process_queue.close()
            process_queue.cancel_join_thread()
    self.started = False

def get_fused_embeddings(
    self,
    texts: list[str] | None = None,
    images: list[Image.Image] | DataLoader | None = None,
    videos: list[str] | DataLoader | None = None,
    task_name: str | None = None,
    prompt_type: PromptType | None = None,
    instruction: str| None = None,

    max_length: int = 512,
    batch_size: int = 32, # NOTE: `batch_size` can be overwritten by the `image_loader.batch_size`.

    show_progress_bar: bool = True,
    convert_to_tensor: bool = True, # NOTE: this is not used in the code.
    **kwargs: Any,
):
    # NOTE: copied from the old get_gme_instruction function.
    # if instruction and not instruction.endswith("."):
    #    instruction += "."
    if isinstance(images, DataLoader):
        image_loader = images
        batch_size = image_loader.batch_size
        image_loader.dataset.transform = None
        image_loader = iter(image_loader)
    else:
        if images is None:
            image_loader = None
        else:
            image_loader = DataLoader(
                images,
                batch_size=batch_size,
                shuffle=False,
                collate_fn=custom_collate_fn,
                num_workers=min(math.floor(os.cpu_count() / 2), 8),
            )
            image_loader = iter(image_loader)
    if image_loader is not None:
        n_batch = len(image_loader)
    elif texts is not None:
        n_batch = len(texts) // batch_size + int(len(texts) % batch_size > 0)
    else:
        assert videos is not None
        n_batch = len(videos) // batch_size + int(len(videos) % batch_size > 0)

    logger.info(
        f"Encoding {n_batch} batches with batch_size {batch_size}" +
        (f', {len(self._workers)} workers.' if self._workers else '.')
    )

    def _check_workers():
        failed = [
            f"{worker.name} (exit code {worker.exitcode})"
            for worker in self._workers
            if not worker.is_alive()
        ]
        if failed:
            raise RuntimeError(f"Encoding worker failed: {', '.join(failed)}")

    def _receive(oq, timeout=0.00125):
        try:
            n, embed = oq.get(timeout=timeout)
            result_dict[n] = embed.cpu()
            pbar.update(1)
            del embed
        except queue.Empty:
            _check_workers()

    result_dict = dict()
    all_embeddings = []
    none_batch = [None] * batch_size
    show_progress_bar = show_progress_bar and n_batch > 100
    with tqdm(total=n_batch, disable=not show_progress_bar, desc="encode", ncols=80) as pbar:
        for n, i in enumerate(range(0, n_batch * batch_size, batch_size)):
            text_batch = none_batch if texts is None else texts[i : i + batch_size]
            img_batch = none_batch if image_loader is None else next(image_loader)
            video_batch = none_batch if videos is None else videos[i : i + batch_size]
            _real_bs = min(len(text_batch), len(img_batch), len(video_batch))
            text_batch = text_batch[:_real_bs]
            img_batch = img_batch[:_real_bs]
            video_batch = video_batch[:_real_bs]
            inputs = dict(
                texts=text_batch, images=img_batch, videos=video_batch,
                instruction=instruction, is_query=(prompt_type is None or prompt_type==PromptType.query),
                max_length=max_length,
            **kwargs)
            if self.device.type == 'cuda':
                rank = n % self.world_size
                _not_put_flag = True
                while _not_put_flag:
                    try:
                        self._input_queues[rank].put((n, inputs), timeout=0.00125)
                        _not_put_flag = False
                    except queue.Full:
                        _receive(self._output_queues[rank])
            else:
                with torch.inference_mode():
                    embeddings = self.model.embed(**inputs, device=self.device)
                all_embeddings.append(embeddings.cpu())
                pbar.update(1)

        if self.device.type == 'cuda':
            while len(result_dict) < n_batch:
                for oq in self._output_queues:
                    _receive(oq)
            all_embeddings = [result_dict[n] for n in range(len(result_dict))]

    all_embeddings = torch.cat(all_embeddings, dim=0)
    return all_embeddings

def custom_collate_fn(batch):
    return batch
