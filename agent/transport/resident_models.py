"""Lazily load each VLM once, on its own GPU, retaining independent context."""
import json
import time
from pathlib import Path
from model_client import ComparisonClient


class ResidentClient(ComparisonClient):
    def __init__(self, spec, device, runtime_dir):
        self.spec = dict(spec)
        self.resident_device = device
        self.runtime_dir = Path(runtime_dir)
        self.peer = None

    def release(self):
        """Release VLM weights before its peer uses the same GPU; retain context."""
        if not hasattr(self, 'model'):
            return
        import gc
        import torch
        del self.model
        gc.collect()
        with torch.cuda.device(self.resident_device):
            torch.cuda.empty_cache()
        self.runtime_dir.mkdir(parents=True, exist_ok=True)
        with (self.runtime_dir / 'model_loads.jsonl').open('a') as stream:
            stream.write(json.dumps(dict(event='unloaded', model=self.spec['name'],
                device=self.resident_device, time=time.time())) + '\n')

    def ask(self, *args, **kwargs):
        if self.peer is not None:
            self.peer.release()
        if not hasattr(self, 'model'):
            ComparisonClient.__init__(self, self.spec, device=self.resident_device)
            self.runtime_dir.mkdir(parents=True, exist_ok=True)
            with (self.runtime_dir / 'model_loads.jsonl').open('a') as stream:
                stream.write(json.dumps(dict(event='loaded', model=self.spec['name'],
                    device=self.resident_device, time=time.time())) + '\n')
        return super().ask(*args, **kwargs)
