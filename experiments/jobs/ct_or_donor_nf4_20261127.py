"""Load the same model revision with NF4 weights and BF16 activations for a separate pilot."""
import hashlib
from importlib.metadata import version
from pathlib import Path

from cognitive_traps_budget_close_20261103 import model_generator
from ct_or_multimode_20261122 import Model, digest, dump


class NF4Model(Model):
    def __init__(self, plan, assets, out):
        import torch
        import transformers

        self.t, self.plan, self.out = torch, plan, out
        torch.manual_seed(42)
        torch.set_float32_matmul_precision('highest')
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        snap = Path(assets['snapshot_path'])
        assert snap.name == assets['revision'] and assets['stage'] == 'prepared'
        for shard in assets['weights']:
            file = snap / shard['file']
            assert file.stat().st_size == shard['bytes'] and digest(file) == shard['sha256']
        quant = transformers.BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type='nf4',
                                               bnb_4bit_use_double_quant=True, bnb_4bit_compute_dtype=torch.bfloat16)
        self.model = transformers.AutoModelForImageTextToText.from_pretrained(
            snap, local_files_only=True, dtype=torch.bfloat16, device_map='cuda:0', attn_implementation='sdpa',
            quantization_config=quant,
        ).eval().requires_grad_(False)
        assert self.model.is_loaded_in_4bit and all(p.device.type == 'cuda' for p in self.model.parameters())
        assert self.model.get_output_embeddings().weight.dtype == torch.bfloat16
        self.tok = transformers.AutoTokenizer.from_pretrained(snap, local_files_only=True, use_fast=True)
        self.blocks = self.model.model.language_model.layers
        assert len(self.blocks) == 64
        self.layers = [plan['layer']]
        self.model.generation_config.repetition_penalty = 1.0
        self.model.generation_config.num_beams = 1
        raw_stop = self.model.generation_config.eos_token_id
        self.eos = sorted({i for i in [self.tok.eos_token_id, *(raw_stop if isinstance(raw_stop, list) else [raw_stop])] if i is not None})
        self.close = self.tok.encode('</think>', add_special_tokens=False)
        self.insert = self.tok.encode('\n</think>\n\n', add_special_tokens=False)
        self.decode_ids = model_generator(self.model, self.tok, self.eos)
        dump(out / 'runtime.json', {'model': assets['model'], 'revision': assets['revision'],
             'gpu': torch.cuda.get_device_name(0), 'dtype': 'NF4 weights and BF16 activations', 'layers': self.layers,
             'model_config_sha256': digest(snap / 'config.json'), 'greedy': True,
             'template_sha256': hashlib.sha256(self.tok.chat_template.encode()).hexdigest(),
             'software': {p: version(p) for p in ('torch', 'transformers', 'accelerate', 'huggingface_hub', 'bitsandbytes')}})
