"""
Contrastive Alignment for Cross-Domain Capability Transfer

Maps domain-specific capability profiles into a shared embedding space,
enabling collaboration patterns learned on source domains to transfer to
target domains.

Referenced in Section 3.4: "capability profiles from D1 and D2 are mapped 
into a shared abstract embedding space through contrastive learning"
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from typing import List, Dict, Tuple
import logging

logger = logging.getLogger(__name__)


class ContrastiveAlignmentModel(nn.Module):
    """
    Contrastive learning model for aligning capability profiles across domains.
    
    Architecture:
    - Encoder: Maps domain-specific capability vectors to shared embedding space
    - Contrastive loss: Places functionally similar agents close together
    """
    
    def __init__(
        self,
        input_dim: int = 6,
        embedding_dim: int = 64,
        hidden_dim: int = 128
    ):
        super().__init__()
        
        self.encoder = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(hidden_dim, embedding_dim)
        )
        
        self.embedding_dim = embedding_dim
        
    def forward(self, capability_profile: torch.Tensor) -> torch.Tensor:
        """
        Encode capability profile into shared embedding space.
        
        Args:
            capability_profile: (batch_size, input_dim) tensor
            
        Returns:
            embedding: (batch_size, embedding_dim) normalized embedding
        """
        embedding = self.encoder(capability_profile)
        # L2 normalize for cosine similarity
        embedding = F.normalize(embedding, p=2, dim=1)
        return embedding


class ContrastiveAlignmentTrainer:
    """
    Trainer for contrastive alignment of capability profiles.
    
    Training data: Pairs of agents with similar functional roles across domains.
    Example: (difficulty-estimator@education, complexity-evaluator@science) → positive pair
    """
    
    def __init__(
        self,
        model: ContrastiveAlignmentModel,
        temperature: float = 0.07,
        learning_rate: float = 1e-3
    ):
        self.model = model
        self.temperature = temperature
        self.optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
        
    def contrastive_loss(
        self,
        embeddings: torch.Tensor,
        labels: torch.Tensor
    ) -> torch.Tensor:
        """
        InfoNCE contrastive loss (NT-Xent).
        
        Args:
            embeddings: (batch_size, embedding_dim) normalized embeddings
            labels: (batch_size,) functional role labels (same label = similar agents)
            
        Returns:
            loss: Scalar contrastive loss
        """
        batch_size = embeddings.shape[0]
        
        # Compute similarity matrix (cosine similarity)
        similarity_matrix = torch.matmul(embeddings, embeddings.T) / self.temperature
        
        # Create positive mask: same functional role
        labels = labels.unsqueeze(1)
        positive_mask = (labels == labels.T).float()
        # Remove self-similarity
        positive_mask.fill_diagonal_(0)
        
        # Compute InfoNCE loss
        # Numerator: similarity to positive pairs
        exp_sim = torch.exp(similarity_matrix)
        positive_sim = (exp_sim * positive_mask).sum(dim=1)
        
        # Denominator: similarity to all pairs (except self)
        mask_self = torch.eye(batch_size, device=embeddings.device).bool()
        exp_sim_masked = exp_sim.masked_fill(mask_self, 0)
        all_sim = exp_sim_masked.sum(dim=1)
        
        # Loss: -log(positive / all)
        loss = -torch.log(positive_sim / (all_sim + 1e-8) + 1e-8)
        loss = loss.mean()
        
        return loss
    
    def train(
        self,
        capability_profiles: List[np.ndarray],
        functional_roles: List[str],
        num_epochs: int = 100,
        batch_size: int = 32
    ) -> Dict[str, List[float]]:
        """
        Train contrastive alignment model.
        
        Args:
            capability_profiles: List of capability vectors from multiple domains
            functional_roles: List of functional role labels (e.g., 'difficulty-estimator')
            num_epochs: Number of training epochs
            batch_size: Batch size
            
        Returns:
            history: Training loss history
        """
        # Convert to tensors
        capabilities = torch.FloatTensor(np.array(capability_profiles))
        
        # Convert role strings to integer labels
        unique_roles = list(set(functional_roles))
        role_to_id = {role: i for i, role in enumerate(unique_roles)}
        role_ids = torch.LongTensor([role_to_id[r] for r in functional_roles])
        
        logger.info(f"Training contrastive alignment: {len(capabilities)} agents, "
                   f"{len(unique_roles)} functional roles")
        
        history = {'loss': []}
        
        for epoch in range(num_epochs):
            # Shuffle data
            perm = torch.randperm(len(capabilities))
            capabilities_shuffled = capabilities[perm]
            role_ids_shuffled = role_ids[perm]
            
            epoch_losses = []
            
            # Mini-batch training
            for i in range(0, len(capabilities), batch_size):
                batch_caps = capabilities_shuffled[i:i+batch_size]
                batch_roles = role_ids_shuffled[i:i+batch_size]
                
                # Forward pass
                embeddings = self.model(batch_caps)
                
                # Compute loss
                loss = self.contrastive_loss(embeddings, batch_roles)
                
                # Backward pass
                self.optimizer.zero_grad()
                loss.backward()
                self.optimizer.step()
                
                epoch_losses.append(loss.item())
            
            avg_loss = np.mean(epoch_losses)
            history['loss'].append(avg_loss)
            
            if (epoch + 1) % 10 == 0:
                logger.info(f"Epoch {epoch+1}/{num_epochs}, Loss: {avg_loss:.4f}")
        
        logger.info("Contrastive alignment training complete")
        return history
    
    def align_capability_profiles(
        self,
        source_profiles: List[np.ndarray],
        target_profiles: List[np.ndarray]
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Align capability profiles from source and target domains.
        
        Args:
            source_profiles: Capability vectors from source domain
            target_profiles: Capability vectors from target domain
            
        Returns:
            source_embeddings: Aligned source embeddings
            target_embeddings: Aligned target embeddings
        """
        self.model.eval()
        
        with torch.no_grad():
            source_caps = torch.FloatTensor(np.array(source_profiles))
            target_caps = torch.FloatTensor(np.array(target_profiles))
            
            source_emb = self.model(source_caps).numpy()
            target_emb = self.model(target_caps).numpy()
        
        return source_emb, target_emb


def create_training_data(
    domains: List[str],
    domain_configs: Dict[str, Dict]
) -> Tuple[List[np.ndarray], List[str]]:
    """
    Create training data for contrastive alignment.
    
    Requires manual annotation of functional role similarities across domains.
    
    Args:
        domains: List of domain names
        domain_configs: Dictionary of domain configurations with agent pools
        
    Returns:
        capability_profiles: List of capability vectors
        functional_roles: List of functional role labels
    """
    capability_profiles = []
    functional_roles = []
    
    # Predefined role mappings across domains
    # These represent functionally similar agents
    role_mappings = {
        'difficulty-estimator': [
            'Question-Difficulty-Evaluator@education',
            'Complexity-Evaluator@science',
            'Skill-Complexity-Analyzer@talent'
        ],
        'knowledge-analyzer': [
            'Knowledge-Gap-Analyzer@education',
            'Innovation-Evaluator@science',
            'Experience-Analyzer@talent'
        ],
        'recommender': [
            'Resource-Type-Recommender@education',
            'Impact-Predictor@science',
            'Career-Trajectory-Predictor@talent'
        ],
        'domain-expert': [
            'Subject-Matter-Expert@education',
            'Domain-Expert-Bio@science',
            'Skill-Matcher@talent'
        ]
    }
    
    # Collect capability profiles with role labels
    for domain in domains:
        config = domain_configs[domain]
        agents = config['agents']
        
        for agent in agents:
            agent_name = f"{agent['name']}@{domain}"
            capability = agent['capability']
            
            # Find functional role
            role = None
            for role_name, agent_list in role_mappings.items():
                if agent_name in agent_list:
                    role = role_name
                    break
            
            if role is not None:
                capability_profiles.append(capability)
                functional_roles.append(role)
    
    logger.info(f"Created {len(capability_profiles)} training examples "
               f"with {len(set(functional_roles))} functional roles")
    
    return capability_profiles, functional_roles


def train_contrastive_alignment(
    domains: List[str] = ['education', 'science', 'talent'],
    output_path: str = 'models/contrastive_alignment.pt'
) -> ContrastiveAlignmentModel:
    """
    Main training pipeline for contrastive alignment.
    
    Args:
        domains: List of domains to align
        output_path: Path to save trained model
        
    Returns:
        model: Trained contrastive alignment model
    """
    # Load domain configurations
    from ada_coalition.domain_configs import get_domain_config
    
    domain_configs = {d: get_domain_config(d) for d in domains}
    
    # Create training data
    capability_profiles, functional_roles = create_training_data(domains, domain_configs)
    
    # Initialize model and trainer
    model = ContrastiveAlignmentModel(
        input_dim=6,  # Capability dimension
        embedding_dim=64,
        hidden_dim=128
    )
    
    trainer = ContrastiveAlignmentTrainer(
        model=model,
        temperature=0.07,
        learning_rate=1e-3
    )
    
    # Train
    history = trainer.train(
        capability_profiles=capability_profiles,
        functional_roles=functional_roles,
        num_epochs=100,
        batch_size=32
    )
    
    # Save model
    import os
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    torch.save(model.state_dict(), output_path)
    logger.info(f"Model saved to {output_path}")
    
    return model


if __name__ == '__main__':
    # Example usage
    logging.basicConfig(level=logging.INFO)
    
    model = train_contrastive_alignment(
        domains=['education', 'science', 'talent'],
        output_path='models/contrastive_alignment.pt'
    )
    
    print("Contrastive alignment training complete!")
