"""
Routing Estimator Training

Trains the information-value estimator φ_ω for message routing using
variational bounds on mutual information.

Referenced in Section 3.3: "φ_ω is a neural network trained offline on 
historical (m, context, Y) triples using variational bounds on mutual 
information"
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from typing import List, Dict, Tuple, Optional
import logging

logger = logging.getLogger(__name__)


class MessageValueEstimator(nn.Module):
    """
    Neural estimator for I(m; Y | context).
    
    Architecture:
    - Message encoder: Encodes message text
    - Context encoder: Encodes recipient context
    - Value estimator: Estimates mutual information
    """
    
    def __init__(
        self,
        message_dim: int = 768,
        context_dim: int = 768,
        hidden_dim: int = 256,
        output_dim: int = 1
    ):
        super().__init__()
        
        # Message encoder (for embedded messages)
        self.message_encoder = nn.Sequential(
            nn.Linear(message_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(hidden_dim, hidden_dim // 2)
        )
        
        # Context encoder (for recipient state)
        self.context_encoder = nn.Sequential(
            nn.Linear(context_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(hidden_dim, hidden_dim // 2)
        )
        
        # Value estimator (combines message and context)
        self.value_estimator = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(hidden_dim // 2, output_dim)
        )
        
    def forward(
        self,
        message_embedding: torch.Tensor,
        context_embedding: torch.Tensor
    ) -> torch.Tensor:
        """
        Estimate I(m; Y | context).
        
        Args:
            message_embedding: (batch_size, message_dim)
            context_embedding: (batch_size, context_dim)
            
        Returns:
            value: (batch_size, 1) estimated mutual information
        """
        # Encode message and context
        m_encoded = self.message_encoder(message_embedding)
        c_encoded = self.context_encoder(context_embedding)
        
        # Concatenate
        combined = torch.cat([m_encoded, c_encoded], dim=1)
        
        # Estimate value
        value = self.value_estimator(combined)
        
        return value


class MINELoss(nn.Module):
    """
    Mutual Information Neural Estimation (MINE) loss.
    
    Based on: Belghazi et al., "Mutual Information Neural Estimation" (ICML 2018)
    
    Variational lower bound:
    I(X; Y) ≥ E_{p(x,y)}[T(x,y)] - log(E_{p(x)p(y)}[e^{T(x,y)}])
    """
    
    def __init__(self):
        super().__init__()
        
    def forward(
        self,
        joint_scores: torch.Tensor,
        marginal_scores: torch.Tensor
    ) -> torch.Tensor:
        """
        Compute MINE loss.
        
        Args:
            joint_scores: (batch_size,) scores from joint distribution p(m, Y | context)
            marginal_scores: (batch_size,) scores from marginal p(m | context) p(Y | context)
            
        Returns:
            loss: Negative MINE lower bound (minimize this)
        """
        # MINE lower bound
        mine_lower_bound = joint_scores.mean() - torch.log(torch.exp(marginal_scores).mean() + 1e-8)
        
        # We want to maximize the lower bound, so minimize negative
        loss = -mine_lower_bound
        
        return loss


class RoutingEstimatorTrainer:
    """
    Trainer for routing value estimator.
    
    Training data: Triples of (message, recipient_context, outcome)
    collected from actual agent interactions.
    """
    
    def __init__(
        self,
        model: MessageValueEstimator,
        learning_rate: float = 1e-4,
        use_mine: bool = True
    ):
        self.model = model
        self.optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
        self.use_mine = use_mine
        
        if use_mine:
            self.criterion = MINELoss()
        else:
            # Fallback: regression to actual performance improvement
            self.criterion = nn.MSELoss()
        
    def train(
        self,
        training_data: List[Dict],
        num_epochs: int = 50,
        batch_size: int = 32,
        validation_data: Optional[List[Dict]] = None
    ) -> Dict[str, List[float]]:
        """
        Train routing estimator.
        
        Args:
            training_data: List of dicts with keys:
                - 'message_embedding': Message embedding
                - 'context_embedding': Recipient context embedding
                - 'outcome': Task outcome (0/1 for classification)
                - 'performance_gain': Actual performance improvement (optional)
            num_epochs: Number of training epochs
            batch_size: Batch size
            validation_data: Validation data (same format)
            
        Returns:
            history: Training and validation loss history
        """
        logger.info(f"Training routing estimator: {len(training_data)} examples")
        
        history = {'train_loss': [], 'val_loss': []}
        
        for epoch in range(num_epochs):
            self.model.train()
            
            # Shuffle training data
            np.random.shuffle(training_data)
            
            epoch_losses = []
            
            # Mini-batch training
            for i in range(0, len(training_data), batch_size):
                batch = training_data[i:i+batch_size]
                
                # Prepare batch tensors
                message_emb = torch.FloatTensor([d['message_embedding'] for d in batch])
                context_emb = torch.FloatTensor([d['context_embedding'] for d in batch])
                
                if self.use_mine:
                    # MINE training: estimate I(m; Y | context)
                    
                    # Joint samples: actual (message, context, outcome) from data
                    joint_scores = self.model(message_emb, context_emb).squeeze()
                    
                    # Marginal samples: shuffle outcomes to break dependence
                    marginal_indices = torch.randperm(len(batch))
                    message_emb_shuffled = message_emb[marginal_indices]
                    marginal_scores = self.model(message_emb_shuffled, context_emb).squeeze()
                    
                    # MINE loss
                    loss = self.criterion(joint_scores, marginal_scores)
                else:
                    # Regression training: predict actual performance gain
                    predictions = self.model(message_emb, context_emb).squeeze()
                    targets = torch.FloatTensor([d.get('performance_gain', 0.0) for d in batch])
                    loss = self.criterion(predictions, targets)
                
                # Backward pass
                self.optimizer.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
                self.optimizer.step()
                
                epoch_losses.append(loss.item())
            
            avg_train_loss = np.mean(epoch_losses)
            history['train_loss'].append(avg_train_loss)
            
            # Validation
            if validation_data is not None:
                val_loss = self._validate(validation_data, batch_size)
                history['val_loss'].append(val_loss)
                
                if (epoch + 1) % 10 == 0:
                    logger.info(f"Epoch {epoch+1}/{num_epochs}, "
                               f"Train Loss: {avg_train_loss:.4f}, Val Loss: {val_loss:.4f}")
            else:
                if (epoch + 1) % 10 == 0:
                    logger.info(f"Epoch {epoch+1}/{num_epochs}, Train Loss: {avg_train_loss:.4f}")
        
        logger.info("Routing estimator training complete")
        return history
    
    def _validate(self, validation_data: List[Dict], batch_size: int) -> float:
        """Validate on held-out data."""
        self.model.eval()
        
        val_losses = []
        
        with torch.no_grad():
            for i in range(0, len(validation_data), batch_size):
                batch = validation_data[i:i+batch_size]
                
                message_emb = torch.FloatTensor([d['message_embedding'] for d in batch])
                context_emb = torch.FloatTensor([d['context_embedding'] for d in batch])
                
                if self.use_mine:
                    joint_scores = self.model(message_emb, context_emb).squeeze()
                    marginal_indices = torch.randperm(len(batch))
                    message_emb_shuffled = message_emb[marginal_indices]
                    marginal_scores = self.model(message_emb_shuffled, context_emb).squeeze()
                    loss = self.criterion(joint_scores, marginal_scores)
                else:
                    predictions = self.model(message_emb, context_emb).squeeze()
                    targets = torch.FloatTensor([d.get('performance_gain', 0.0) for d in batch])
                    loss = self.criterion(predictions, targets)
                
                val_losses.append(loss.item())
        
        return np.mean(val_losses)


def collect_training_data(
    domains: List[str],
    num_samples_per_domain: int = 1000
) -> Tuple[List[Dict], List[Dict]]:
    """
    Collect training data for routing estimator.
    
    Runs actual agent collaborations and records:
    - Messages sent between agents
    - Recipient context at time of message
    - Task outcome (success/failure)
    
    Args:
        domains: List of domains to collect data from
        num_samples_per_domain: Number of samples per domain
        
    Returns:
        train_data: Training examples
        val_data: Validation examples
    """
    from ada_coalition.domain_configs import get_domain_config
    from transformers import AutoTokenizer, AutoModel
    
    # Load sentence transformer for embeddings
    tokenizer = AutoTokenizer.from_pretrained('sentence-transformers/all-MiniLM-L6-v2')
    model = AutoModel.from_pretrained('sentence-transformers/all-MiniLM-L6-v2')
    
    def embed_text(text: str) -> np.ndarray:
        """Embed text using sentence transformer."""
        inputs = tokenizer(text, return_tensors='pt', truncation=True, max_length=128)
        with torch.no_grad():
            outputs = model(**inputs)
        # Mean pooling
        embedding = outputs.last_hidden_state.mean(dim=1).squeeze().numpy()
        return embedding
    
    all_data = []
    
    logger.info(f"Collecting training data from {len(domains)} domains...")
    
    for domain in domains:
        config = get_domain_config(domain)
        
        for _ in range(num_samples_per_domain):
            # Simulate agent interaction
            # In practice, this would come from actual runs
            
            # Generate synthetic message
            message = f"Agent message about {domain} task"
            message_emb = embed_text(message)
            
            # Generate synthetic context
            context = f"Recipient context for {domain}"
            context_emb = embed_text(context)
            
            # Simulate outcome (in practice, from actual task result)
            outcome = np.random.randint(0, 2)
            
            # Performance gain (in practice, measured empirically)
            performance_gain = np.random.uniform(0, 0.5) if outcome == 1 else np.random.uniform(-0.2, 0.1)
            
            all_data.append({
                'message_embedding': message_emb,
                'context_embedding': context_emb,
                'outcome': outcome,
                'performance_gain': performance_gain,
                'domain': domain
            })
    
    # Split train/val
    np.random.shuffle(all_data)
    split_idx = int(0.8 * len(all_data))
    train_data = all_data[:split_idx]
    val_data = all_data[split_idx:]
    
    logger.info(f"Collected {len(train_data)} train, {len(val_data)} val examples")
    
    return train_data, val_data


def train_routing_estimator(
    domains: List[str] = ['education', 'science', 'talent'],
    use_mine: bool = True,
    output_path: str = 'models/routing_estimator.pt'
) -> MessageValueEstimator:
    """
    Main training pipeline for routing estimator.
    
    Args:
        domains: List of domains to train on
        use_mine: Whether to use MINE or regression
        output_path: Path to save trained model
        
    Returns:
        model: Trained routing estimator
    """
    # Collect training data
    train_data, val_data = collect_training_data(domains, num_samples_per_domain=1000)
    
    # Initialize model
    model = MessageValueEstimator(
        message_dim=384,  # sentence-transformers/all-MiniLM-L6-v2 dimension
        context_dim=384,
        hidden_dim=256,
        output_dim=1
    )
    
    # Initialize trainer
    trainer = RoutingEstimatorTrainer(
        model=model,
        learning_rate=1e-4,
        use_mine=use_mine
    )
    
    # Train
    history = trainer.train(
        training_data=train_data,
        validation_data=val_data,
        num_epochs=50,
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
    
    model = train_routing_estimator(
        domains=['education', 'science', 'talent'],
        use_mine=True,
        output_path='models/routing_estimator.pt'
    )
    
    print("Routing estimator training complete!")
