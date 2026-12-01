"""Greedy decoding plus explicit CUDA/seed controls and encoded-input audit."""
import hashlib
import os

SEED = 42
GREEDY_SETTINGS = dict(do_sample=False, num_beams=1)


def configure_determinism():
    import random
    import numpy as np
    import torch
    os.environ['CUBLAS_WORKSPACE_CONFIG'] = ':4096:8'
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    torch.cuda.manual_seed_all(SEED)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.use_deterministic_algorithms(True)
    return dict(seed=SEED, do_sample=False, num_beams=1, deterministic_algorithms=True,
                cudnn_benchmark=False, cudnn_deterministic=True, allow_tf32=False,
                cublas_workspace_config=os.environ['CUBLAS_WORKSPACE_CONFIG'])


def input_fingerprint(text, inputs, messages):
    import torch
    paths = [block['image'] for message in messages if isinstance(message.get('content'), list)
             for block in message['content'] if block.get('type') == 'image']
    from canonical_context import ABSOLUTE
    if any(path in text for path in paths) or ABSOLUTE.search(text):
        raise RuntimeError('Filesystem path leaked into rendered model text')
    tensors = {}
    for name, tensor in inputs.items():
        if not isinstance(tensor, torch.Tensor):
            continue
        raw = tensor.detach().cpu().contiguous().view(torch.uint8).numpy().tobytes()
        tensors[name] = dict(dtype=str(tensor.dtype), shape=list(tensor.shape),
                             sha256=hashlib.sha256(raw).hexdigest())
    return dict(rendered_text_sha256=hashlib.sha256(text.encode()).hexdigest(),
                encoded_tensors=tensors, filesystem_paths_absent_from_rendered_text=True)
