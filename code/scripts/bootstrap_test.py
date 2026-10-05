"""
Bootstrap Statistical Tests

Implements bootstrap confidence intervals and paired significance tests
for comparing AdaCoalition with baselines.

Referenced in paper: "bootstrap confidence intervals and paired tests 
provided in Appendix"
"""

import numpy as np
from typing import List, Dict, Tuple
import json
import logging
from scipy import stats

logger = logging.getLogger(__name__)


class BootstrapStatistics:
    """Bootstrap-based statistical testing for multi-agent systems."""
    
    def __init__(
        self,
        num_bootstrap_samples: int = 10000,
        confidence_level: float = 0.95,
        random_seed: int = 42
    ):
        self.num_bootstrap_samples = num_bootstrap_samples
        self.confidence_level = confidence_level
        self.random_seed = random_seed
        
        np.random.seed(random_seed)
    
    def bootstrap_confidence_interval(
        self,
        data: np.ndarray,
        statistic_fn=np.mean
    ) -> Tuple[float, float, float]:
        """
        Compute bootstrap confidence interval.
        
        Args:
            data: 1D array of observations
            statistic_fn: Function to compute statistic (default: mean)
            
        Returns:
            point_estimate: Point estimate of statistic
            lower_bound: Lower bound of CI
            upper_bound: Upper bound of CI
        """
        n = len(data)
        bootstrap_statistics = []
        
        # Bootstrap resampling
        for _ in range(self.num_bootstrap_samples):
            # Sample with replacement
            bootstrap_sample = np.random.choice(data, size=n, replace=True)
            bootstrap_stat = statistic_fn(bootstrap_sample)
            bootstrap_statistics.append(bootstrap_stat)
        
        bootstrap_statistics = np.array(bootstrap_statistics)
        
        # Compute point estimate
        point_estimate = statistic_fn(data)
        
        # Compute percentile CI
        alpha = 1 - self.confidence_level
        lower_percentile = (alpha / 2) * 100
        upper_percentile = (1 - alpha / 2) * 100
        
        lower_bound = np.percentile(bootstrap_statistics, lower_percentile)
        upper_bound = np.percentile(bootstrap_statistics, upper_percentile)
        
        return point_estimate, lower_bound, upper_bound
    
    def paired_bootstrap_test(
        self,
        method_a: np.ndarray,
        method_b: np.ndarray,
        alternative: str = 'two-sided'
    ) -> Dict[str, float]:
        """
        Paired bootstrap test for comparing two methods.
        
        Tests H0: mean(method_a) = mean(method_b)
        
        Args:
            method_a: Performance of method A (e.g., AdaCoalition)
            method_b: Performance of method B (e.g., baseline)
            alternative: 'two-sided', 'greater', or 'less'
            
        Returns:
            result: Dictionary with test statistics and p-value
        """
        assert len(method_a) == len(method_b), "Arrays must have same length"
        
        n = len(method_a)
        
        # Compute observed difference
        observed_diff = np.mean(method_a) - np.mean(method_b)
        
        # Bootstrap sampling of differences
        bootstrap_diffs = []
        
        for _ in range(self.num_bootstrap_samples):
            # Sample paired observations with replacement
            indices = np.random.choice(n, size=n, replace=True)
            bootstrap_a = method_a[indices]
            bootstrap_b = method_b[indices]
            
            bootstrap_diff = np.mean(bootstrap_a) - np.mean(bootstrap_b)
            bootstrap_diffs.append(bootstrap_diff)
        
        bootstrap_diffs = np.array(bootstrap_diffs)
        
        # Compute p-value
        if alternative == 'two-sided':
            p_value = np.mean(np.abs(bootstrap_diffs) >= np.abs(observed_diff))
        elif alternative == 'greater':
            # Test if method_a > method_b
            p_value = np.mean(bootstrap_diffs <= 0)
        elif alternative == 'less':
            # Test if method_a < method_b
            p_value = np.mean(bootstrap_diffs >= 0)
        else:
            raise ValueError(f"Unknown alternative: {alternative}")
        
        # Effect size (Cohen's d)
        pooled_std = np.sqrt((np.var(method_a) + np.var(method_b)) / 2)
        cohens_d = observed_diff / (pooled_std + 1e-8)
        
        return {
            'observed_difference': float(observed_diff),
            'p_value': float(p_value),
            'cohens_d': float(cohens_d),
            'significant': p_value < (1 - self.confidence_level),
            'alternative': alternative
        }
    
    def multiple_comparisons_correction(
        self,
        p_values: List[float],
        method: str = 'bonferroni'
    ) -> List[float]:
        """
        Apply multiple comparisons correction.
        
        Args:
            p_values: List of uncorrected p-values
            method: 'bonferroni' or 'holm'
            
        Returns:
            corrected_p_values: Adjusted p-values
        """
        p_values = np.array(p_values)
        n = len(p_values)
        
        if method == 'bonferroni':
            # Bonferroni correction
            corrected = p_values * n
            corrected = np.minimum(corrected, 1.0)
        
        elif method == 'holm':
            # Holm-Bonferroni correction
            sorted_indices = np.argsort(p_values)
            sorted_p = p_values[sorted_indices]
            
            corrected = np.zeros(n)
            for i in range(n):
                corrected[sorted_indices[i]] = min(
                    sorted_p[i] * (n - i),
                    1.0
                )
        
        else:
            raise ValueError(f"Unknown correction method: {method}")
        
        return corrected.tolist()


def load_experiment_results(
    results_file: str
) -> Dict[str, np.ndarray]:
    """
    Load experimental results from JSON file.
    
    Expected format:
    {
        "AdaCoalition": [0.696, 0.698, 0.694, ...],  # F1 scores across seeds
        "AgentPrune": [0.649, 0.651, 0.647, ...],
        ...
    }
    
    Args:
        results_file: Path to results JSON
        
    Returns:
        results: Dictionary mapping method names to performance arrays
    """
    with open(results_file, 'r') as f:
        data = json.load(f)
    
    # Convert to numpy arrays
    results = {method: np.array(scores) for method, scores in data.items()}
    
    return results


def run_bootstrap_analysis(
    results_file: str,
    reference_method: str = 'AdaCoalition',
    output_file: str = None
) -> Dict[str, Dict]:
    """
    Run complete bootstrap analysis.
    
    Args:
        results_file: Path to experimental results
        reference_method: Reference method (e.g., AdaCoalition)
        output_file: Path to save bootstrap results (optional)
        
    Returns:
        analysis: Dictionary with CIs and paired tests
    """
    logger.info(f"Loading results from {results_file}")
    results = load_experiment_results(results_file)
    
    logger.info(f"Running bootstrap analysis with {len(results)} methods")
    
    bs = BootstrapStatistics(num_bootstrap_samples=10000, confidence_level=0.95)
    
    analysis = {}
    
    # Compute confidence intervals for all methods
    logger.info("\n" + "="*60)
    logger.info("CONFIDENCE INTERVALS (95%)")
    logger.info("="*60)
    
    for method, scores in results.items():
        point_est, lower, upper = bs.bootstrap_confidence_interval(scores)
        
        analysis[method] = {
            'mean': point_est,
            'ci_lower': lower,
            'ci_upper': upper,
            'ci_width': upper - lower
        }
        
        logger.info(f"{method:20s}: {point_est:.3f} [{lower:.3f}, {upper:.3f}]")
    
    # Paired comparisons with reference method
    if reference_method in results:
        logger.info("\n" + "="*60)
        logger.info(f"PAIRED TESTS vs {reference_method}")
        logger.info("="*60)
        
        reference_scores = results[reference_method]
        p_values = []
        
        for method, scores in results.items():
            if method == reference_method:
                continue
            
            # Paired bootstrap test
            test_result = bs.paired_bootstrap_test(
                method_a=reference_scores,
                method_b=scores,
                alternative='greater'  # Test if reference > baseline
            )
            
            analysis[method]['paired_test'] = test_result
            p_values.append(test_result['p_value'])
            
            logger.info(f"\n{reference_method} vs {method}:")
            logger.info(f"  Difference: {test_result['observed_difference']:+.4f}")
            logger.info(f"  P-value: {test_result['p_value']:.4f}")
            logger.info(f"  Cohen's d: {test_result['cohens_d']:.3f}")
            logger.info(f"  Significant: {test_result['significant']}")
        
        # Multiple comparisons correction
        corrected_p = bs.multiple_comparisons_correction(p_values, method='holm')
        
        logger.info("\n" + "="*60)
        logger.info("MULTIPLE COMPARISONS CORRECTION (Holm-Bonferroni)")
        logger.info("="*60)
        
        idx = 0
        for method in results.keys():
            if method == reference_method:
                continue
            
            logger.info(f"{method:20s}: p_corrected = {corrected_p[idx]:.4f}")
            analysis[method]['paired_test']['p_value_corrected'] = corrected_p[idx]
            idx += 1
    
    # Save results
    if output_file:
        with open(output_file, 'w') as f:
            json.dump(analysis, f, indent=2)
        logger.info(f"\nBootstrap analysis saved to {output_file}")
    
    return analysis


def main():
    """Main entry point for bootstrap analysis."""
    import argparse
    
    parser = argparse.ArgumentParser(description='Bootstrap statistical tests')
    parser.add_argument('--results', type=str, required=True,
                        help='Path to experimental results JSON')
    parser.add_argument('--reference', type=str, default='AdaCoalition',
                        help='Reference method for comparisons')
    parser.add_argument('--output', type=str, default=None,
                        help='Output file for bootstrap results')
    parser.add_argument('--num-samples', type=int, default=10000,
                        help='Number of bootstrap samples')
    parser.add_argument('--confidence', type=float, default=0.95,
                        help='Confidence level')
    
    args = parser.parse_args()
    
    # Run analysis
    analysis = run_bootstrap_analysis(
        results_file=args.results,
        reference_method=args.reference,
        output_file=args.output
    )
    
    print("\n" + "="*60)
    print("BOOTSTRAP ANALYSIS COMPLETE")
    print("="*60)


if __name__ == '__main__':
    logging.basicConfig(level=logging.INFO)
    main()
