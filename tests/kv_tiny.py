"""A LlamaBackend for the tiny random-weights GGUFs of experiments/17_kv_line (make_tiny_gguf.py), for the tests marked
`tiny` (tests/test_kv_reads_tiny.py). The tiny vocabulary has no single "</think>" token and no chat template, which
LlamaBackend's constructor expects; the latent engine needs neither, so this backend skips them. CPU only."""
import os
import threading

from penumbra.runtime.llm import SAMPLING, LlamaBackend


class TinyBackend(LlamaBackend):
    def __init__(self, model_path, n_ctx=4096):
        from llama_cpp import Llama

        self.model_path = str(model_path)
        self.name = os.path.basename(self.model_path)
        self.size_bytes = os.path.getsize(self.model_path)
        self.n_ctx = n_ctx
        self.temperature = SAMPLING["temp"]
        self.llm = Llama(model_path=self.model_path, n_gpu_layers=0, n_ctx=n_ctx, verbose=False)
        self.n_layers = None
        self.lock = threading.Lock()
        self.max_prompt_tokens = 0
        self.think_stripped = 0
        self.template_check = "n/a (tiny test model)"
        self.stop_ids = {self.llm.token_eos()}
        for t in (b"<|im_end|>", b"<|endoftext|>"):
            self.stop_ids.update(self.llm.tokenize(t, add_bos=False, special=True))
        self.think_close_id, self.close_ids = None, []
