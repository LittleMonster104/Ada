"""
Generate and Save Task Splits

Creates reproducible task splits (train/val/test) for all domains
and saves task IDs for exact reproducibility.

Ensures all methods evaluate on identical task samples.
"""

import os
import json
import numpy as np
from typing import Dict, List
import logging

logger = logging.getLogger(__name__)


def generate_task_splits(
    domain: str,
    total_tasks: int,
    num_test_tasks: int = 30,
    val_ratio: float = 0.15,
    seed: int = 42
) -> Dict[str, List[int]]:
    """
    Generate train/val/test splits with fixed seed.
    
    Args:
        domain: Domain name
        total_tasks: Total number of available tasks
        num_test_tasks: Number of test tasks to sample
        val_ratio: Ratio of train tasks to use for validation
        seed: Random seed for reproducibility
        
    Returns:
        splits: Dictionary with 'train', 'val', 'test' task indices
    """
    np.random.seed(seed)
    
    # All task indices
    all_indices = np.arange(total_tasks)
    np.random.shuffle(all_indices)
    
    # Test split: fixed 30 tasks
    test_indices = all_indices[:num_test_tasks].tolist()
    
    # Remaining for train/val
    remaining_indices = all_indices[num_test_tasks:]
    
    # Val split
    num_val = int(len(remaining_indices) * val_ratio)
    val_indices = remaining_indices[:num_val].tolist()
    train_indices = remaining_indices[num_val:].tolist()
    
    splits = {
        'train': train_indices,
        'val': val_indices,
        'test': test_indices,
        'metadata': {
            'domain': domain,
            'total_tasks': total_tasks,
            'num_train': len(train_indices),
            'num_val': len(val_indices),
            'num_test': len(test_indices),
            'seed': seed,
            'val_ratio': val_ratio
        }
    }
    
    logger.info(f"{domain}: {len(train_indices)} train, {len(val_indices)} val, "
               f"{len(test_indices)} test tasks")
    
    return splits


def save_splits(
    splits: Dict[str, List[int]],
    output_path: str
):
    """Save splits to JSON file."""
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    
    with open(output_path, 'w') as f:
        json.dump(splits, f, indent=2)
    
    logger.info(f"Splits saved to {output_path}")


def load_splits(
    splits_path: str
) -> Dict[str, List[int]]:
    """Load splits from JSON file."""
    with open(splits_path, 'r') as f:
        splits = json.load(f)
    return splits


def generate_all_domain_splits(
    output_dir: str = 'data/splits',
    seed: int = 42
):
    """
    Generate splits for all domains.
    
    Domain-specific total task counts (approximate):
    - Education (EdNet-KT3): ~13,000 students, can create many tasks
    - Science (AIBS/PeerRead): ~5,000 proposals
    - Talent (Resume): ~30,000 resume-job pairs
    """
    domains_config = {
        'education': {
            'total_tasks': 1000,  # Sampled from larger dataset
            'num_test_tasks': 30
        },
        'science': {
            'total_tasks': 500,
            'num_test_tasks': 30
        },
        'talent': {
            'total_tasks': 1000,
            'num_test_tasks': 30
        }
    }
    
    logger.info("="*60)
    logger.info("Generating Task Splits")
    logger.info("="*60)
    
    for domain, config in domains_config.items():
        logger.info(f"\n{domain.upper()}:")
        
        splits = generate_task_splits(
            domain=domain,
            total_tasks=config['total_tasks'],
            num_test_tasks=config['num_test_tasks'],
            seed=seed
        )
        
        output_path = os.path.join(output_dir, f"{domain}_splits_seed{seed}.json")
        save_splits(splits, output_path)
    
    logger.info("\n" + "="*60)
    logger.info("All splits generated successfully")
    logger.info("="*60)


def verify_splits_consistency(
    splits_dir: str = 'data/splits',
    seed: int = 42
):
    """
    Verify that splits are consistent across domains.
    
    Checks:
    1. All domains have 30 test tasks
    2. No overlap between train/val/test
    3. Seed is correct
    """
    domains = ['education', 'science', 'talent']
    
    logger.info("\n" + "="*60)
    logger.info("Verifying Split Consistency")
    logger.info("="*60)
    
    all_valid = True
    
    for domain in domains:
        splits_path = os.path.join(splits_dir, f"{domain}_splits_seed{seed}.json")
        
        if not os.path.exists(splits_path):
            logger.error(f"Missing splits file: {splits_path}")
            all_valid = False
            continue
        
        splits = load_splits(splits_path)
        
        # Check metadata
        metadata = splits.get('metadata', {})
        if metadata.get('seed') != seed:
            logger.error(f"{domain}: Incorrect seed {metadata.get('seed')} != {seed}")
            all_valid = False
        
        # Check test size
        test_size = len(splits['test'])
        if test_size != 30:
            logger.error(f"{domain}: Test size {test_size} != 30")
            all_valid = False
        
        # Check no overlap
        train_set = set(splits['train'])
        val_set = set(splits['val'])
        test_set = set(splits['test'])
        
        overlap_train_val = train_set & val_set
        overlap_train_test = train_set & test_set
        overlap_val_test = val_set & test_set
        
        if overlap_train_val:
            logger.error(f"{domain}: Train-Val overlap: {len(overlap_train_val)} tasks")
            all_valid = False
        if overlap_train_test:
            logger.error(f"{domain}: Train-Test overlap: {len(overlap_train_test)} tasks")
            all_valid = False
        if overlap_val_test:
            logger.error(f"{domain}: Val-Test overlap: {len(overlap_val_test)} tasks")
            all_valid = False
        
        if all([not overlap_train_val, not overlap_train_test, not overlap_val_test]):
            logger.info(f"{domain}: ✓ Valid (train={len(train_set)}, "
                       f"val={len(val_set)}, test={len(test_set)})")
    
    if all_valid:
        logger.info("\n✓ All splits are valid and consistent")
    else:
        logger.error("\n✗ Some splits have issues")
    
    return all_valid


def create_splits_readme(output_dir: str = 'data/splits'):
    """Create README explaining the splits."""
    readme_content = """# Task Splits

This directory contains reproducible train/validation/test splits for all domains.

## Files

- `education_splits_seed42.json`: Education domain (EdNet-KT3)
- `science_splits_seed42.json`: Science domain (AIBS/PeerRead)
- `talent_splits_seed42.json`: Talent management domain (Resume corpus)

## Format

Each JSON file contains:

```json
{
  "train": [0, 15, 23, ...],      // Training task indices
  "val": [5, 12, 18, ...],         // Validation task indices
  "test": [1, 2, 3, ..., 30],      // Test task indices (30 tasks)
  "metadata": {
    "domain": "education",
    "total_tasks": 1000,
    "num_train": 850,
    "num_val": 120,
    "num_test": 30,
    "seed": 42,
    "val_ratio": 0.15
  }
}
```

## Reproducibility

All experiments use:
- **Test tasks**: Fixed 30 tasks (seed=42)
- **Seeds**: 5 random seeds (0-4) for each test task
- **Total observations**: 30 tasks × 5 seeds = 150 per method per domain

## Usage

```python
from scripts.generate_splits import load_splits

# Load splits
splits = load_splits('data/splits/education_splits_seed42.json')

# Get test task indices
test_indices = splits['test']  # [1, 2, 3, ..., 30]

# Load actual test tasks
test_tasks = [dataset[i] for i in test_indices]
```

## Verification

Run verification script:

```bash
python scripts/generate_splits.py --verify
```

This checks:
- All domains have 30 test tasks
- No overlap between train/val/test
- Correct seed used
"""
    
    readme_path = os.path.join(output_dir, 'README.md')
    with open(readme_path, 'w') as f:
        f.write(readme_content)
    
    logger.info(f"README created at {readme_path}")


def main():
    """Main entry point."""
    import argparse
    
    parser = argparse.ArgumentParser(description='Generate task splits')
    parser.add_argument('--output-dir', type=str, default='data/splits',
                        help='Output directory for splits')
    parser.add_argument('--seed', type=int, default=42,
                        help='Random seed')
    parser.add_argument('--verify', action='store_true',
                        help='Verify existing splits')
    
    args = parser.parse_args()
    
    if args.verify:
        verify_splits_consistency(args.output_dir, args.seed)
    else:
        generate_all_domain_splits(args.output_dir, args.seed)
        create_splits_readme(args.output_dir)
        verify_splits_consistency(args.output_dir, args.seed)


if __name__ == '__main__':
    logging.basicConfig(level=logging.INFO)
    main()
