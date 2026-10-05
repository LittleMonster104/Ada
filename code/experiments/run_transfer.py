"""
Cross-Domain Transfer Experiments (Table 3)

Implements zero-training and few-shot transfer experiments:
- Train meta-policy on source domain
- Apply to target domain without retraining (zero-training)
- Apply with 50 target examples (few-shot)

Results reported in Table 3 of the paper.
"""

import os
import json
import numpy as np
from typing import Dict, List, Tuple
import logging
from datetime import datetime

from ada_coalition.meta_learning.maml import MetaLearner
from ada_coalition.domain_configs import get_domain_config
from ada_coalition.utils.logger import setup_logger

logger = setup_logger(__name__)


class CrossDomainTransferExperiment:
    """Cross-domain transfer experiment framework."""
    
    def __init__(
        self,
        domains: List[str] = ['education', 'science', 'talent'],
        num_tasks: int = 30,
        num_seeds: int = 5,
        few_shot_size: int = 50,
        output_dir: str = 'artifacts/transfer_results'
    ):
        self.domains = domains
        self.num_tasks = num_tasks
        self.num_seeds = num_seeds
        self.few_shot_size = few_shot_size
        self.output_dir = output_dir
        
        os.makedirs(output_dir, exist_ok=True)
    
    def run_all_transfers(self) -> Dict[str, any]:
        """
        Run all source→target transfer pairs.
        
        Returns:
            results: Dictionary with retention percentages for each transfer
        """
        results = {}
        all_retentions = []
        
        logger.info("="*60)
        logger.info("Cross-Domain Transfer Experiments")
        logger.info("="*60)
        
        # Run all source→target pairs
        for source_domain in self.domains:
            for target_domain in self.domains:
                if source_domain == target_domain:
                    continue  # Skip same-domain
                
                pair_name = f"{source_domain}_to_{target_domain}"
                logger.info(f"\n{'='*60}")
                logger.info(f"Transfer: {source_domain} → {target_domain}")
                logger.info(f"{'='*60}")
                
                # Run transfer experiment
                result = self.run_transfer_pair(source_domain, target_domain)
                results[pair_name] = result
                all_retentions.append(result['retention'])
                
                logger.info(f"Zero-training F1: {result['zero_training_f1']:.3f}")
                logger.info(f"Full-training F1: {result['full_training_f1']:.3f}")
                logger.info(f"Retention: {result['retention']:.1f}%")
        
        # Compute average retention
        avg_retention = np.mean(all_retentions)
        results['average_retention'] = avg_retention
        
        logger.info(f"\n{'='*60}")
        logger.info(f"Average Retention: {avg_retention:.1f}%")
        logger.info(f"{'='*60}")
        
        # Save results
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        output_file = os.path.join(self.output_dir, f"transfer_results_{timestamp}.json")
        with open(output_file, 'w') as f:
            json.dump(results, f, indent=2)
        logger.info(f"Results saved to: {output_file}")
        
        return results
    
    def run_transfer_pair(
        self,
        source_domain: str,
        target_domain: str
    ) -> Dict[str, float]:
        """
        Run transfer from source to target domain.
        
        Args:
            source_domain: Source domain name
            target_domain: Target domain name
            
        Returns:
            result: Dictionary with F1 scores and retention
        """
        # 1. Get domain configs
        source_config = get_domain_config(source_domain)
        target_config = get_domain_config(target_domain)
        
        # 2. Meta-train on source domain
        logger.info(f"Meta-training on {source_domain}...")
        meta_learner = MetaLearner(
            num_inner_steps=5,
            inner_lr=0.01,
            meta_lr=0.001
        )
        
        # Load source training tasks
        source_train_tasks = self._load_tasks(source_domain, 'train', limit=100)
        
        # Meta-train
        theta_star = meta_learner.meta_train(
            tasks=source_train_tasks,
            num_epochs=10,
            batch_size=4
        )
        logger.info(f"Meta-training complete. θ* learned.")
        
        # 3. Zero-training transfer to target
        logger.info(f"Zero-training transfer to {target_domain}...")
        target_test_tasks = self._load_tasks(target_domain, 'test', limit=self.num_tasks)
        
        zero_training_results = []
        for seed in range(self.num_seeds):
            np.random.seed(seed)
            
            # Apply meta-policy directly without target-domain training
            policy = meta_learner.create_policy(theta_star, target_config)
            f1 = self._evaluate_policy(policy, target_test_tasks)
            zero_training_results.append(f1)
        
        zero_training_f1 = np.mean(zero_training_results)
        logger.info(f"Zero-training F1: {zero_training_f1:.3f} ± {np.std(zero_training_results):.3f}")
        
        # 4. Full-training on target (baseline)
        logger.info(f"Full-training on {target_domain} (for comparison)...")
        target_train_tasks = self._load_tasks(target_domain, 'train', limit=100)
        
        full_learner = MetaLearner(
            num_inner_steps=5,
            inner_lr=0.01,
            meta_lr=0.001
        )
        theta_full = full_learner.meta_train(
            tasks=target_train_tasks,
            num_epochs=10,
            batch_size=4
        )
        
        full_training_results = []
        for seed in range(self.num_seeds):
            np.random.seed(seed)
            policy = full_learner.create_policy(theta_full, target_config)
            f1 = self._evaluate_policy(policy, target_test_tasks)
            full_training_results.append(f1)
        
        full_training_f1 = np.mean(full_training_results)
        logger.info(f"Full-training F1: {full_training_f1:.3f} ± {np.std(full_training_results):.3f}")
        
        # 5. Few-shot adaptation (optional)
        logger.info(f"Few-shot adaptation with {self.few_shot_size} examples...")
        few_shot_tasks = self._load_tasks(target_domain, 'train', limit=self.few_shot_size)
        
        # Adapt theta_star with few-shot examples
        theta_adapted = meta_learner.adapt(theta_star, few_shot_tasks, num_steps=3)
        
        few_shot_results = []
        for seed in range(self.num_seeds):
            np.random.seed(seed)
            policy = meta_learner.create_policy(theta_adapted, target_config)
            f1 = self._evaluate_policy(policy, target_test_tasks)
            few_shot_results.append(f1)
        
        few_shot_f1 = np.mean(few_shot_results)
        few_shot_recovery = (few_shot_f1 / full_training_f1) * 100
        logger.info(f"Few-shot F1: {few_shot_f1:.3f} ({few_shot_recovery:.1f}% recovery)")
        
        # 6. Compute retention
        retention = (zero_training_f1 / full_training_f1) * 100
        
        return {
            'source_domain': source_domain,
            'target_domain': target_domain,
            'zero_training_f1': float(zero_training_f1),
            'full_training_f1': float(full_training_f1),
            'few_shot_f1': float(few_shot_f1),
            'retention': float(retention),
            'few_shot_recovery': float(few_shot_recovery),
            'num_tasks': self.num_tasks,
            'num_seeds': self.num_seeds,
            'few_shot_size': self.few_shot_size
        }
    
    def _load_tasks(
        self,
        domain: str,
        split: str,
        limit: int = None
    ) -> List[Dict]:
        """
        Load tasks from a domain.
        
        Args:
            domain: Domain name
            split: 'train', 'val', or 'test'
            limit: Maximum number of tasks
            
        Returns:
            tasks: List of task dictionaries
        """
        # Import domain-specific dataset loader
        if domain == 'education':
            from datasets.ednet import load_ednet
            data = load_ednet(split=split)
        elif domain == 'science':
            from datasets.aibs import load_aibs
            data = load_aibs(split=split)
        elif domain == 'talent':
            from datasets.resume import load_resume
            data = load_resume(split=split)
        else:
            raise ValueError(f"Unknown domain: {domain}")
        
        # Sample tasks
        if limit is not None and len(data) > limit:
            np.random.seed(42)  # Fixed seed for reproducibility
            indices = np.random.choice(len(data), limit, replace=False)
            data = [data[i] for i in indices]
        
        return data
    
    def _evaluate_policy(
        self,
        policy: any,
        test_tasks: List[Dict]
    ) -> float:
        """
        Evaluate a policy on test tasks.
        
        Args:
            policy: Learned policy
            test_tasks: Test task instances
            
        Returns:
            f1: Macro F1 score
        """
        from sklearn.metrics import f1_score
        
        all_predictions = []
        all_labels = []
        
        for task in test_tasks:
            # Run policy on task
            predictions = policy.predict(task)
            labels = task['labels']
            
            all_predictions.extend(predictions)
            all_labels.extend(labels)
        
        # Compute F1
        f1 = f1_score(all_labels, all_predictions, average='macro', zero_division=0)
        return f1


def main():
    """Main entry point for transfer experiments."""
    import argparse
    
    parser = argparse.ArgumentParser(description='Cross-domain transfer experiments')
    parser.add_argument('--domains', nargs='+', default=['education', 'science', 'talent'],
                        help='Domains to evaluate')
    parser.add_argument('--num-tasks', type=int, default=30,
                        help='Number of test tasks per domain')
    parser.add_argument('--num-seeds', type=int, default=5,
                        help='Number of random seeds')
    parser.add_argument('--few-shot-size', type=int, default=50,
                        help='Number of few-shot examples')
    parser.add_argument('--output-dir', type=str, default='artifacts/transfer_results',
                        help='Output directory')
    
    args = parser.parse_args()
    
    # Run experiments
    experiment = CrossDomainTransferExperiment(
        domains=args.domains,
        num_tasks=args.num_tasks,
        num_seeds=args.num_seeds,
        few_shot_size=args.few_shot_size,
        output_dir=args.output_dir
    )
    
    results = experiment.run_all_transfers()
    
    print("\n" + "="*60)
    print("TRANSFER RESULTS SUMMARY")
    print("="*60)
    print(f"Average Retention: {results['average_retention']:.1f}%")
    print("\nPer-transfer breakdown:")
    for pair_name, result in results.items():
        if pair_name == 'average_retention':
            continue
        print(f"  {pair_name}: {result['retention']:.1f}% "
              f"(zero={result['zero_training_f1']:.3f}, full={result['full_training_f1']:.3f})")


if __name__ == '__main__':
    main()
