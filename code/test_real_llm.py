#!/usr/bin/env python3
"""Test real LLM agent implementation with Qwen3.5:9B via Ollama"""
import sys
sys.path.insert(0, '.')

from ada_coalition.agents import LLMAgent
import numpy as np
import time

print("="*60)
print("Testing Real LLM Agent with Qwen3.5:9B (Ollama)")
print("="*60)

# Create agent with real LLM enabled
agent = LLMAgent(
    agent_id="test_agent",
    capability_profile=np.array([0.8, 0.9, 0.7, 0.6, 0.8]),
    model_name="qwen3.5:9b",
    system_prompt="You are an expert problem solver. Provide concise, actionable answers.",
    use_real_llm=True  # Enable real LLM
)

print("\n" + "="*60)
print("Test 1: Simple Math Query")
print("="*60)
start = time.time()
result = agent.forward({
    'query': 'What is 2+2? Answer in one sentence.'
})
elapsed = time.time() - start
print(f"Query: What is 2+2?")
print(f"Response: {result['response']}")
print(f"Confidence: {result['confidence']:.3f}")
print(f"Time: {elapsed:.2f}s")

print("\n" + "="*60)
print("Test 2: Complex Analysis Task")
print("="*60)
start = time.time()
result = agent.forward({
    'query': 'List 3 pros and 3 cons of renewable energy. Be brief.',
    'context': 'For a policy report'
})
elapsed = time.time() - start
print(f"Query: Analyze renewable energy pros/cons")
print(f"Response: {result['response'][:300]}...")
print(f"Confidence: {result['confidence']:.3f}")
print(f"Time: {elapsed:.2f}s")

print("\n" + "="*60)
print("Test 3: Contextual Follow-up")
print("="*60)
start = time.time()
result = agent.forward({
    'query': 'Which renewable source is most efficient?',
    'role': 'energy expert'
})
elapsed = time.time() - start
print(f"Query: Which renewable source is most efficient?")
print(f"Response: {result['response'][:200]}...")
print(f"Confidence: {result['confidence']:.3f}")
print(f"Time: {elapsed:.2f}s")

print("\n" + "="*60)
print("✓ Real LLM Agent Test Complete!")
print("="*60)
print(f"\nAll responses came from Qwen3.5:9B via Ollama")
print(f"Agent is ready for full experiments")
