import json
from pathlib import Path
import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM
from benchmark import forward_chunk

def main():
    manifest = json.loads(Path('kv_cache_sprint/input_manifest.json').read_text())
    sample = torch.load('kv_cache_sprint/validation_tokens.pt', weights_only=True)[0, :512].cuda()
    model = AutoModelForCausalLM.from_pretrained(manifest['model_snapshot'], torch_dtype=torch.bfloat16, attn_implementation='sdpa').cuda().eval()
    for dtype in [torch.bfloat16, torch.float16, torch.float32]:
        model.to(dtype=dtype)
        with torch.inference_mode():
            direct = model(input_ids=sample[None], use_cache=False).logits.float()
            first = forward_chunk(model, sample[None, :256], None, 0)
            second = forward_chunk(model, sample[None, 256:], first.past_key_values, 256)
            cached = torch.cat([first.logits.float(), second.logits.float()], dim=1)
            loss_direct = F.cross_entropy(direct[0, :-1], sample[1:]).item()
            loss_cached = F.cross_entropy(cached[0, :-1], sample[1:]).item()
            print(dtype, 'direct_nll', loss_direct, 'cached_nll', loss_cached,
                  'first_diff', (direct[:, :256] - cached[:, :256]).abs().max().item(),
                  'second_diff', (direct[:, 256:] - cached[:, 256:]).abs().max().item(), flush=True)
        del direct, cached, first, second

if __name__ == '__main__':
    main()
