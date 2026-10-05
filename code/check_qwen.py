#!/usr/bin/env python3
"""Check for available Qwen models"""
import os
from pathlib import Path

# Check common HuggingFace cache locations
home = Path.home()
cache_dirs = [
    home.joinpath('.cache', 'huggingface', 'hub'),
    home.joinpath('.cache', 'modelscope', 'hub'),
]

print('=== Searching for Qwen models ===')
for cache_dir in cache_dirs:
    if cache_dir.exists():
        print(f'\nChecking: {cache_dir}')
        for item in cache_dir.iterdir():
            if 'qwen' in item.name.lower():
                print(f'  Found: {item.name}')

# Check for alternative model names
print('\n=== Trying alternative Qwen model names ===')
from transformers import AutoTokenizer

alternatives = [
    'Qwen/Qwen2.5-9B',
    'Qwen/Qwen2-9B-Instruct',
    'Qwen/Qwen2-9B',
    'Qwen/Qwen-9B',
    'qwen/Qwen2.5-9B-Instruct',
    'Qwen/Qwen2.5-3B-Instruct',  # User mentioned having 3B locally
]

working_model = None
for model_name in alternatives:
    try:
        print(f'Trying {model_name}...', end=' ')
        tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
        print('✓ SUCCESS')
        working_model = model_name
        break
    except Exception as e:
        print(f'✗ Not found')

if working_model:
    print(f'\n✓ Will use: {working_model}')
else:
    print('\n✗ No Qwen model found locally')
    print('Note: Network restrictions prevent downloading from HuggingFace')
