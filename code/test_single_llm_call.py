"""Test a single LLM call with extensive debugging"""
import sys
import time
sys.path.insert(0, '.')

from ada_coalition.agents import LLMAgent
import numpy as np

print("="*60)
print("Single LLM Call Debug Test")
print("="*60)

# Create agent
print("\n1. Creating agent...")
agent = LLMAgent(
    agent_id="debug_agent",
    capability_profile=np.array([0.8, 0.9, 0.7, 0.6, 0.8]),
    model_name="qwen2.5vl:3b"
)
print(f"✓ Agent created with model: {agent.model_name}")

# Make a simple call
print("\n2. Making LLM call...")
print("   (qwen2.5vl:3b should respond in <2 seconds)")

start = time.time()
result = agent.forward({'query': 'What is 2+2? Answer in one word.'})
elapsed = time.time() - start

print(f"\n3. Call completed in {elapsed:.1f} seconds")
print(f"   Response: {result['response']}")
print(f"   Confidence: {result['confidence']}")

if elapsed < 5:
    print("\n✓ Call speed excellent (<5s)")
elif elapsed > 60:
    print("\n⚠️  WARNING: Call very slow - might timeout in experiments")
else:
    print("\n✓ Call speed acceptable")

print("\n" + "="*60)
print("Test complete - Ready for full experiments")
