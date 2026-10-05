"""Test Qwen model loading and inference"""
import sys
import numpy as np
from ada_coalition.agents import LLMAgent

def test_qwen_ollama():
    print("="*60)
    print("Testing Qwen3.5:9B via Ollama")
    print("="*60)
    
    # Create agent
    print("\nCreating LLM agent...")
    agent = LLMAgent(
        agent_id="test_agent",
        capability_profile=np.array([0.8, 0.9, 0.7, 0.6, 0.8]),
        system_prompt="You are a helpful AI assistant.",
        use_real_llm=True
    )
    
    # Test inference
    print("\nTesting inference...")
    test_queries = [
        "What is 2+2?",
        "Explain machine learning in one sentence.",
        "Summarize the key idea of multi-agent collaboration."
    ]
    
    for i, query in enumerate(test_queries, 1):
        print(f"\n[Test {i}] Query: {query}")
        print("Calling Qwen via Ollama...")
        result = agent.forward({'query': query})
        print(f"Response: {result['response'][:200]}...")
        print(f"Confidence: {result['confidence']:.2f}")
    
    print("\n" + "="*60)
    print("✓ Qwen model test completed!")
    print("="*60)

if __name__ == "__main__":
    test_qwen_ollama()
