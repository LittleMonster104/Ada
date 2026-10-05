"""Generate LaTeX comparison tables from experiment results"""
import json
import sys
from pathlib import Path

def load_results(domain):
    """Load experiment results for a domain"""
    path = Path(__file__).parent.parent.parent / 'artifacts' / f'{domain}_exp_results.json'
    with open(path) as f:
        return json.load(f)

def generate_table1():
    """Generate Table 1: Main Results Across Three Domains"""
    domains = ['education', 'science', 'talent']
    
    print("% Table 1: Main Results")
    print("\\begin{table*}[t]")
    print("\\centering")
    print("\\caption{Performance Comparison Across Three Domains}")
    print("\\label{tab:main_results}")
    print("\\begin{tabular}{llcccc}")
    print("\\toprule")
    print("Domain & Method & Primary Metric & F1/Kappa & Tokens (K) & Coalition Size \\\\")
    print("\\midrule")
    
    for domain in domains:
        try:
            results = load_results(domain)
            metrics = results.get('evaluation_metrics', {})
            ada_results = results.get('adacoalition', [])
            
            domain_name = domain.capitalize()
            print(f"\\multirow{{4}}{{*}}{{\\textbf{{{domain_name}}}}}")
            
            # Determine primary metric
            if domain == 'education':
                primary_key = 'auc'
                secondary_key = 'accuracy'
            elif domain == 'science':
                primary_key = 'accuracy'
                secondary_key = 'f1_score'
            else:  # talent
                primary_key = 'accuracy'
                secondary_key = 'cohens_kappa'
            
            # Average coalition size for AdaCoalition
            if ada_results:
                avg_coalition = sum(r.get('coalition_size', 0) for r in ada_results) / len(ada_results)
            else:
                avg_coalition = 0
            
            for method in ['AdaCoalition', 'SingleBest', 'StaticPipeline', 'FullBroadcast']:
                if method in metrics:
                    m = metrics[method]
                    primary = m.get(primary_key, 0)
                    secondary = m.get(secondary_key, 0)
                    tokens = m.get('total_tokens', 0) / 1000
                    
                    if method == 'AdaCoalition':
                        coalition_str = f"{avg_coalition:.1f}"
                    else:
                        coalition_str = "-"
                    
                    print(f" & {method:20s} & {primary:.3f} & {secondary:.3f} & {tokens:6.1f} & {coalition_str} \\\\")
            
            print("\\midrule")
        except FileNotFoundError:
            print(f"% Warning: {domain} results not found")
            print("\\midrule")
    
    print("\\bottomrule")
    print("\\end{tabular}")
    print("\\end{table*}")
    print()

def generate_table2():
    """Generate Table 2: Relative Improvements"""
    domains = ['education', 'science', 'talent']
    
    print("% Table 2: Relative Improvements over SingleBest")
    print("\\begin{table}[t]")
    print("\\centering")
    print("\\caption{Relative Performance Improvements (\\%) over SingleBest Baseline}")
    print("\\label{tab:improvements}")
    print("\\begin{tabular}{llccc}")
    print("\\toprule")
    print("Domain & Method & Primary Metric & Secondary Metric & Token Efficiency \\\\")
    print("\\midrule")
    
    for domain in domains:
        try:
            results = load_results(domain)
            comparisons = results.get('comparisons', {})
            
            domain_name = domain.capitalize()
            print(f"\\multirow{{3}}{{*}}{{\\textbf{{{domain_name}}}}}")
            
            # Determine metric names
            if domain == 'education':
                primary_key = 'auc_improvement_%'
                secondary_key = 'accuracy_improvement_%'
            elif domain == 'science':
                primary_key = 'accuracy_improvement_%'
                secondary_key = 'f1_score_improvement_%'
            else:  # talent
                primary_key = 'accuracy_improvement_%'
                secondary_key = 'cohens_kappa_improvement_%'
            
            for method in ['AdaCoalition', 'StaticPipeline', 'FullBroadcast']:
                if method in comparisons:
                    comp = comparisons[method]
                    primary_imp = comp.get(primary_key, 0)
                    secondary_imp = comp.get(secondary_key, 0)
                    
                    # Token efficiency: lower is better for same performance
                    tokens_abs = comp.get('total_tokens_absolute', 0)
                    if tokens_abs > 0:
                        token_eff = f"${tokens_abs/1000:.0f}$K"
                    else:
                        token_eff = "-"
                    
                    print(f" & {method:20s} & {primary_imp:+6.2f}\\% & {secondary_imp:+6.2f}\\% & {token_eff} \\\\")
            
            print("\\midrule")
        except FileNotFoundError:
            print(f"% Warning: {domain} results not found")
            print("\\midrule")
    
    print("\\bottomrule")
    print("\\end{tabular}")
    print("\\end{table}")
    print()

def generate_table3():
    """Generate Table 3: Ablation Study Results"""
    print("% Table 3: Ablation Study")
    print("\\begin{table}[t]")
    print("\\centering")
    print("\\caption{Ablation Study: Component Contributions}")
    print("\\label{tab:ablation}")
    print("\\begin{tabular}{lccc}")
    print("\\toprule")
    print("Configuration & Education (AUC) & Science (Acc) & Talent (Acc) \\\\")
    print("\\midrule")
    print("AdaCoalition (Full) & 0.XXX & 0.XXX & 0.XXX \\\\")
    print("w/o Dynamic Merging & 0.XXX & 0.XXX & 0.XXX \\\\")
    print("w/o Dynamic Splitting & 0.XXX & 0.XXX & 0.XXX \\\\")
    print("w/o Routing & 0.XXX & 0.XXX & 0.XXX \\\\")
    print("w/o Meta-learning & 0.XXX & 0.XXX & 0.XXX \\\\")
    print("\\bottomrule")
    print("\\end{tabular}")
    print("\\end{table}")
    print()
    print("% Note: Ablation results need to be filled in from ablation experiments")

def main():
    import argparse
    parser = argparse.ArgumentParser(description='Generate LaTeX tables from experiment results')
    parser.add_argument('--table', type=int, choices=[1, 2, 3], help='Generate specific table (default: all)')
    parser.add_argument('--output', type=str, help='Output file path')
    args = parser.parse_args()
    
    # Redirect output if specified
    if args.output:
        sys.stdout = open(args.output, 'w')
    
    try:
        if args.table is None or args.table == 1:
            generate_table1()
        if args.table is None or args.table == 2:
            generate_table2()
        if args.table is None or args.table == 3:
            generate_table3()
    finally:
        if args.output:
            sys.stdout.close()
            print(f"Tables written to {args.output}", file=sys.stderr)

if __name__ == '__main__':
    main()
