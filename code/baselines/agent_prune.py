"""
AgentPrune Baseline Implementation

Based on: Zhang et al., "Cut the Crap: An Economical Communication Pipeline 
for LLM-based Multi-Agent Systems" (ICLR 2025)

Core idea: Iteratively prune agents with smallest marginal contribution.
"""

import numpy as np
from typing import List, Dict, Any, Tuple
import logging

logger = logging.getLogger(__name__)


class AgentPrune:
    """
    AgentPrune baseline: agent-level selection via marginal contribution analysis.
    
    Algorithm:
    1. Start with full agent pool
    2. For each agent, compute marginal contribution (performance drop if removed)
    3. Remove agent with smallest positive marginal contribution
    4. Repeat until removing any agent hurts performance
    """
    
    def __init__(
        self,
        agents: List[Any],
        threshold: float = 0.01,
        max_iterations: int = 20,
        use_validation: bool = True
    ):
        """
        Args:
            agents: List of available agents
            threshold: Minimum marginal contribution to keep an agent
            max_iterations: Maximum pruning iterations
            use_validation: Whether to use validation set for pruning
        """
        self.agents = agents
        self.threshold = threshold
        self.max_iterations = max_iterations
        self.use_validation = use_validation
        self.selected_agents = None
        
    def select_agents(
        self,
        task: Dict[str, Any],
        validation_data: List[Dict] = None
    ) -> List[Any]:
        """
        Select optimal agent subset via iterative pruning.
        
        Args:
            task: Task specification
            validation_data: Validation examples for estimating performance
            
        Returns:
            selected_agents: Pruned agent subset
        """
        # Start with all agents
        current_agents = self.agents.copy()
        
        # Compute baseline performance with all agents
        baseline_perf = self._evaluate_agents(current_agents, task, validation_data)
        logger.info(f"Baseline performance with {len(current_agents)} agents: {baseline_perf:.3f}")
        
        # Iterative pruning
        for iteration in range(self.max_iterations):
            if len(current_agents) <= 1:
                logger.info("Only 1 agent remaining, stopping.")
                break
                
            # Compute marginal contribution for each agent
            marginal_contributions = []
            for i, agent in enumerate(current_agents):
                # Create subset without this agent
                subset = current_agents[:i] + current_agents[i+1:]
                subset_perf = self._evaluate_agents(subset, task, validation_data)
                
                # Marginal contribution = baseline - performance_without_agent
                # Positive means agent is helpful
                marginal = baseline_perf - subset_perf
                marginal_contributions.append((i, agent, marginal))
                
            # Sort by marginal contribution (ascending)
            marginal_contributions.sort(key=lambda x: x[2])
            
            # Get agent with smallest marginal contribution
            idx, agent_to_remove, min_marginal = marginal_contributions[0]
            
            logger.info(f"Iteration {iteration+1}: Agent {idx} marginal={min_marginal:.4f}")
            
            # Stop if removing any agent hurts performance too much
            if min_marginal > self.threshold:
                logger.info(f"All agents contribute >{self.threshold}, stopping.")
                break
                
            # Remove agent with smallest marginal contribution
            current_agents.pop(idx)
            baseline_perf = self._evaluate_agents(current_agents, task, validation_data)
            logger.info(f"Removed agent {idx}, new performance: {baseline_perf:.3f}")
            
        self.selected_agents = current_agents
        logger.info(f"AgentPrune selected {len(current_agents)}/{len(self.agents)} agents")
        
        return current_agents
    
    def _evaluate_agents(
        self,
        agents: List[Any],
        task: Dict[str, Any],
        validation_data: List[Dict] = None
    ) -> float:
        """
        Evaluate agent subset performance.
        
        Args:
            agents: Agent subset
            task: Task specification
            validation_data: Validation examples
            
        Returns:
            performance: Estimated F1 or accuracy
        """
        if validation_data is None or len(validation_data) == 0:
            # No validation data, use heuristic based on agent capabilities
            return self._heuristic_performance(agents, task)
        
        # Run agents on validation data
        correct = 0
        total = len(validation_data)
        
        for example in validation_data:
            # Simple majority voting
            predictions = []
            for agent in agents:
                try:
                    pred = agent.predict(example['input'])
                    predictions.append(pred)
                except Exception as e:
                    logger.warning(f"Agent prediction failed: {e}")
                    continue
            
            if not predictions:
                continue
                
            # Majority vote
            final_pred = max(set(predictions), key=predictions.count)
            if final_pred == example['label']:
                correct += 1
        
        return correct / total if total > 0 else 0.0
    
    def _heuristic_performance(
        self,
        agents: List[Any],
        task: Dict[str, Any]
    ) -> float:
        """
        Heuristic performance estimate based on agent-task match.
        
        Uses capability profiles to estimate performance without running inference.
        """
        if not agents:
            return 0.0
            
        # Get task requirements
        task_reqs = task.get('requirements', None)
        if task_reqs is None:
            # No requirements specified, assume uniform
            return len(agents) / (len(self.agents) + 1)
        
        # Compute coverage of task requirements
        coverage = 0.0
        for req in task_reqs:
            # Check if any agent can handle this requirement
            req_covered = any(
                self._agent_can_handle(agent, req) 
                for agent in agents
            )
            if req_covered:
                coverage += 1.0
        
        coverage /= len(task_reqs)
        
        # Penalize redundancy (too many agents)
        redundancy_penalty = min(0.1 * len(agents), 0.3)
        
        return coverage - redundancy_penalty
    
    def _agent_can_handle(self, agent: Any, requirement: Any) -> bool:
        """Check if agent can handle a requirement."""
        # Check if agent has capability profile
        if not hasattr(agent, 'capability'):
            return False
            
        capability = agent.capability
        
        # Cosine similarity or simple overlap
        if isinstance(requirement, (list, np.ndarray)) and isinstance(capability, (list, np.ndarray)):
            req_arr = np.array(requirement)
            cap_arr = np.array(capability)
            similarity = np.dot(req_arr, cap_arr) / (np.linalg.norm(req_arr) * np.linalg.norm(cap_arr) + 1e-8)
            return similarity > 0.5
        
        return True  # Default to True if can't compute
    
    def run(
        self,
        task: Dict[str, Any],
        test_data: List[Dict]
    ) -> Dict[str, Any]:
        """
        Full pipeline: select agents, then run on test data.
        
        Args:
            task: Task specification
            test_data: Test examples
            
        Returns:
            results: Dictionary with predictions and metrics
        """
        # Select agents (use first 20% of test data as validation for pruning)
        val_size = max(1, len(test_data) // 5)
        validation_data = test_data[:val_size]
        actual_test_data = test_data[val_size:]
        
        selected_agents = self.select_agents(task, validation_data)
        
        # Run on test data
        predictions = []
        labels = []
        
        for example in actual_test_data:
            # Collect predictions from selected agents
            agent_preds = []
            for agent in selected_agents:
                try:
                    pred = agent.predict(example['input'])
                    agent_preds.append(pred)
                except Exception as e:
                    logger.warning(f"Prediction failed: {e}")
                    continue
            
            if not agent_preds:
                # No predictions, use random
                predictions.append(0)
            else:
                # Majority vote
                final_pred = max(set(agent_preds), key=agent_preds.count)
                predictions.append(final_pred)
            
            labels.append(example['label'])
        
        # Compute metrics
        from sklearn.metrics import accuracy_score, f1_score, cohen_kappa_score
        
        results = {
            'predictions': predictions,
            'labels': labels,
            'accuracy': accuracy_score(labels, predictions),
            'f1': f1_score(labels, predictions, average='macro', zero_division=0),
            'kappa': cohen_kappa_score(labels, predictions),
            'num_agents_selected': len(selected_agents),
            'num_agents_total': len(self.agents),
            'selected_agent_ids': [id(a) for a in selected_agents]
        }
        
        return results


def create_agentprune_baseline(agents: List[Any], **kwargs) -> AgentPrune:
    """Factory function to create AgentPrune baseline."""
    return AgentPrune(agents, **kwargs)
