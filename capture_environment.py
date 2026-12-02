import hashlib
import json
import platform
from importlib.metadata import version
from pathlib import Path

root = Path('kv_cache_sprint')
input_file = root / 'validation_tokens.pt'
hash_value = hashlib.sha256(input_file.read_bytes()).hexdigest()
manifest = {'validation_tokens_sha256': hash_value, 'python': platform.python_version(),
            'torch': version('torch'), 'transformers': version('transformers'),
            'datasets': version('datasets'), 'huggingface_hub': version('huggingface-hub')}
(root / 'environment.json').write_text(json.dumps(manifest, indent=2) + '\n')
print('Saved package versions and validation token file hash')
