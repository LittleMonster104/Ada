#!/usr/bin/env python3
"""
Batch runner for real LLM experiments
This will take 12-24 hours to complete all experiments
"""
import subprocess
import sys
from datetime import datetime
from pathlib import Path

def run_experiment(domain: str, script_name: str, num_tasks: int, output_dir: Path):
    """Run a single experiment"""
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    log_file = output_dir / f"real_llm_{domain}_{num_tasks}_{timestamp}.log"
    
    print(f"\n{'='*60}")
    print(f"Running: {domain.upper()} Domain ({num_tasks} tasks)")
    print(f"Started: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"Log: {log_file}")
    print(f"{'='*60}\n")
    
    cmd = [
        sys.executable,
        f"experiments/{script_name}",
        "--num_tasks", str(num_tasks)
    ]
    
    # Add --use_real_llm for education (others default to True)
    if domain == "education":
        cmd.append("--use_real_llm")
    
    with open(log_file, 'w') as f:
        result = subprocess.run(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True
        )
        f.write(result.stdout)
        print(result.stdout)
    
    print(f"\nCompleted: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    return result.returncode == 0

def main():
    output_dir = Path(".")
    
    print("="*60)
    print("Real LLM Experiments Batch Runner")
    print("="*60)
    print(f"\nStarted: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"Output directory: {output_dir}")
    print("\n⚠️  IMPORTANT: This will take 12-24 hours!")
    print("\nEstimated times per domain:")
    print("  - Education (50 tasks):  ~2-3 hours")
    print("  - Science (50 tasks):    ~2-3 hours")
    print("  - Talent (50 tasks):     ~2-3 hours")
    print("\nPress Ctrl+C to cancel in next 5 seconds...")
    
    import time
    try:
        time.sleep(5)
    except KeyboardInterrupt:
        print("\n\nCancelled by user.")
        return
    
    experiments = [
        ("education", "run_education.py", 50),
        ("science", "run_science.py", 50),
        ("talent", "run_talent.py", 50),
    ]
    
    results = {}
    for domain, script, num_tasks in experiments:
        success = run_experiment(domain, script, num_tasks, output_dir)
        results[domain] = "✓ Success" if success else "✗ Failed"
    
    print("\n" + "="*60)
    print("All Experiments Complete!")
    print(f"Finished: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print("="*60)
    print("\nResults:")
    for domain, status in results.items():
        print(f"  {domain:12s}: {status}")
    
    print("\nOutput files:")
    print(f"  - {output_dir}/education_exp_results.json")
    print(f"  - {output_dir}/science_exp_results.json")
    print(f"  - {output_dir}/talent_exp_results.json")
    print(f"\nLogs: {output_dir}/real_llm_*_*.log")

if __name__ == "__main__":
    main()
