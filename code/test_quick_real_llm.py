#!/usr/bin/env python3
"""Quick test with real LLM - just 3 tasks to verify it works"""
import sys
import numpy as np
from pathlib import Path

# Add parent directory to path
sys.path.insert(0, str(Path(__file__).parent))

from ada_coalition import CoalitionFormation, InformationRouter
from ada_coalition.agents import LLMAgent, CapabilityProfile
from ada_coalition.utils import ExperimentLogger
from datasets import EdNetDataset

print("="*60)
print("Quick Real LLM Test (3 tasks)")
print("="*60)

# Create logger
logger = ExperimentLogger("quick_test", "../artifacts")

# Create agents with real LLM
print("\nCreating agents with real LLM...")
agents = []
dimensions = ['reasoning', 'knowledge_retrieval', 'data_analysis']

for i, dim in enumerate(dimensions):
    profile = CapabilityProfile.specialist_profile(dim, strength=0.85)
    agent = LLMAgent(
        agent_id=f"agent_{i}_{dim}",
        capability_profile=profile,
        system_prompt=f"You are an expert in {dim} for educational tasks.",
        use_real_llm=True
    )
    agents.append(agent)

print(f"✓ Created {len(agents)} agents")

# Load minimal dataset
print("\nLoading dataset (minimal)...")
dataset = EdNetDataset(data_dir="../data/EdNet-KT3", num_users=100).load()
tasks = dataset.get_task_batch(batch_size=3)
print(f"✓ Loaded {len(tasks)} tasks")

# Test AdaCoalition
print("\n" + "="*60)
print("Running AdaCoalition with Real LLM")
print("="*60)

coalition_former = CoalitionFormation(theta_merge=0.15, theta_split=0.85)
router = InformationRouter(beta=0.1)

results = []
for i, task in enumerate(tasks, 1):
    print(f"\nTask {i}/{len(tasks)}")
    print(f"  Query: {task.get('query', '')[:80]}...")
    
    requirement = task.get('requirement', np.array([0.8, 0.9, 0.7]))
    
    # Form coalition - expects dict of {task_id: requirement}
    task_requirements = {f"task_{i}": requirement}
    coalitions = coalition_former.form_coalitions(agents, task_requirements)
    coalition_agent_ids = coalitions[f"task_{i}"]  # This is a set of agent IDs
    print(f"  Coalition size: {len(coalition_agent_ids)}")
    
    # Get actual agent objects from IDs
    agent_dict = {a.agent_id: a for a in agents}
    selected_agents = [agent_dict[aid] for aid in list(coalition_agent_ids)[:2]]
    print(f"  Selected agents: {[a.agent_id for a in selected_agents]}")
    
    # Get responses
    responses = []
    for agent in selected_agents:
        print(f"    Calling {agent.agent_id}...", end=" ", flush=True)
        response = agent.forward(task)
        responses.append(response)
        print(f"conf={response['confidence']:.2f}")
    
    # Aggregate
    if responses:
        best_response = max(responses, key=lambda r: r['confidence'])
        results.append({
            'task_id': i,
            'coalition_size': len(coalition_agent_ids),
            'confidence': best_response['confidence'],
            'response': best_response['response'][:100]
        })
        print(f"  ✓ Best confidence: {best_response['confidence']:.3f}")
    
print("\n" + "="*60)
print("Test Complete!")
print("="*60)

# Print summary
print(f"\nResults Summary:")
print(f"  Total tasks: {len(results)}")
print(f"  Avg confidence: {np.mean([r['confidence'] for r in results]):.3f}")
print(f"  Avg coalition size: {np.mean([r['coalition_size'] for r in results]):.1f}")

print("\n✓ Real LLM integration verified!")
print("Ready to run full experiments.")
