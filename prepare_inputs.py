import json
from pathlib import Path
import torch
from datasets import load_dataset
from huggingface_hub import HfApi, snapshot_download
from transformers import AutoTokenizer

ROOT = Path('kv_cache_sprint')
MODEL = 'Qwen/Qwen2.5-1.5B'
DATASET = 'Salesforce/wikitext'

def main():
    manifest_path = ROOT / 'input_manifest.json'
    if manifest_path.exists():
        previous = json.loads(manifest_path.read_text())
        model_revision = previous['model_revision']
        dataset_revision = previous['dataset_revision']
    else:
        api = HfApi()
        model_revision = api.model_info(MODEL).sha
        dataset_revision = api.dataset_info(DATASET).sha
    print('Downloading pinned model:', model_revision, flush=True)
    snapshot = snapshot_download(MODEL, revision=model_revision, allow_patterns=['*.json', '*.safetensors', '*.txt', '*.model'])
    tokenizer = AutoTokenizer.from_pretrained(snapshot)
    print('Loading pinned WikiText-103 validation split:', dataset_revision, flush=True)
    dataset = load_dataset(DATASET, 'wikitext-103-raw-v1', split='validation', revision=dataset_revision)
    text = '\n\n'.join(row['text'] for row in dataset if row['text'].strip())
    ids = tokenizer(text, add_special_tokens=False, return_tensors='pt')['input_ids'][0]
    samples = ids[:15 * 4096].reshape(15, 4096).contiguous()
    ROOT.mkdir(exist_ok=True)
    token_path = ROOT / 'validation_tokens.pt'
    if token_path.exists():
        original = torch.load(token_path, weights_only=True)
        if not torch.equal(samples, original):
            raise ValueError('Regenerated tokens differ from the existing validation set')
    else:
        torch.save(samples, token_path)
    manifest = {'model': MODEL, 'model_revision': model_revision, 'model_snapshot': snapshot,
                'dataset': DATASET, 'dataset_config': 'wikitext-103-raw-v1',
                'dataset_revision': dataset_revision, 'split': 'validation',
                'selection': 'first 15 non-overlapping 4096-token blocks after joining nonempty rows with two newlines',
                'tokenizer_add_special_tokens': False, 'samples': 15, 'tokens_per_sample': 4096}
    (ROOT / 'input_manifest.json').write_text(json.dumps(manifest, indent=2) + '\n')
    print('Saved input tokens:', tuple(samples.shape), flush=True)

if __name__ == '__main__':
    main()
