# AdaCoalition Implementation

Implementation of AdaCoalition

## Project Structure

```
code/
├── ada_coalition/           # Core framework package
│   ├── agents/             # Agent definitions
│   │   ├── base_agent.py   # Base agent class
│   │   ├── llm_agent.py    # LLM-backed agents
│   │   └── capability.py   # Capability profiles
│   ├── coalition/          # Coalition formation
│   │   ├── formation.py    # Algorithm 1: Merge-Split Coalition Formation
│   │   ├── stability.py    # Core stability analysis
│   │   └── metrics.py      # Performance metrics
│   ├── routing/            # Information routing
│   │   ├── router.py       # Adaptive message routing
│   │   └── value_function.py  # Value estimation
│   ├── meta_learning/      # Cross-domain transfer
│   │   └── maml.py         # MAML implementation
│   └── utils/
│       └── logger.py       # Experiment logging
├── datasets/               # Dataset loaders
│   ├── ednet.py           # EdNet-KT3 (education)
│   ├── aibs.py            # AIBS peer review (science)
│   └── resume.py          # Resume corpus (talent)
├── baselines/             # Baseline implementations
│   ├── single_best.py     # Single best agent
│   ├── static_pipeline.py # Fixed pipeline
│   └── full_broadcast.py  # Full communication
├── experiments/           # Experiment scripts
│   ├── run_education.py
│   ├── run_science.py
│   ├── run_talent.py
│   └── run_ablation.py
├── configs/              # Configuration files
│   ├── education.yaml
│   ├── science.yaml
│   └── talent.yaml
└── scripts/              # Utility scripts
    └── download_datasets.sh
```

## Quick Start

### 1. Installation


### 2. Setup Data Directories

```bash
# Create data directories
mkdir -p ./data/ednet
mkdir -p ./data/aibs
mkdir -p ./data/resume

# Create output directory
mkdir -p ./artifacts
```

### 3. Download Datasets

```bash
cd scripts
chmod +x download_datasets.sh
./download_datasets.sh
```

**Note**: Some datasets require manual download:
- **EdNet-KT3**: http://bit.ly/ednet-kt3
- **AIBS Peer Review**: https://www.aibs.org/spars/open-peer-review-data-sets.html
- **Resume Corpus**: https://github.com/florex/resume_corpus

If datasets are not available, the code will automatically generate synthetic data for testing.

## Running Experiments

### Education Domain (EdNet-KT3)

```bash
python experiments/run_education.py
```

**Output**: `./artifacts/education_exp_results.json`

### Science Domain (AIBS Peer Review)

```bash
python experiments/run_science.py
```

**Output**: `./artifacts/science_exp_results.json`

### Talent Domain (Resume Matching)

```bash
python experiments/run_talent.py
```

**Output**: `./artifacts/talent_exp_results.json`

### Ablation Studies

```bash
python experiments/run_ablation_complete.py --all-domains
```

**Output**: `./artifacts/ablation_results/`

### Cross-Domain Transfer (Table 3)

```bash
python experiments/run_transfer.py --all-domains --num-tasks 30 --num-seeds 5
```

**Output**: `./artifacts/transfer_results/`

### Multi-Turn Dialogue Summarization (Appendix)

```bash
python experiments/run_dialogue.py --num-dialogues 30 --num-seeds 5
```

**Output**: `./artifacts/dialogue_results/`

**Note**: This experiment uses synthetic dialogues generated following the SAMSum corpus format due to data access limitations, as noted in the paper Appendix.

### Cross-LLM Validation with Gemma4:e2b (Appendix A)

```bash
python experiments/run_gemma.py --domains education science talent
```

**Output**: `./artifacts/gemma_results/`

## Key Components

### 1. Coalition Formation (Algorithm 1)

```python
from ada_coalition import CoalitionFormation

coalition_former = CoalitionFormation(
    theta_merge=0.3,  # Merge threshold
    theta_split=0.7,  # Split threshold
    max_iterations=20
)

coalitions = coalition_former.form_coalitions(agents, task_requirements)
```

### 2. Information Routing

```python
from ada_coalition.routing import InformationRouter

router = InformationRouter(beta=0.1)  # Cost-performance tradeoff

recipients = router.route_message(
    message=message,
    sender_id=sender_id,
    potential_recipients=agent_ids,
    contexts=agent_contexts
)
```

### 3. Meta-Learning (MAML)

```python
from ada_coalition.meta_learning import MetaCoalitionLearner

meta_learner = MetaCoalitionLearner(capability_dim=5)
meta_learner.meta_train(domain_tasks)

# Quick adaptation to new domain
adapted_model = meta_learner.adapt_to_new_domain(few_shot_examples)
```

## Configuration

Edit YAML files in `configs/` to customize experiments:

```yaml
# Example: education.yaml
experiment:
  name: education_domain
  domain: education
  
agents:
  num_agents: 5
  capability_dim: 5
  
coalition:
  theta_merge: 0.3
  theta_split: 0.7
```

## Baselines

Three baseline methods are implemented:

1. **SingleBest**: Route each task to the single best-matching agent
2. **StaticPipeline**: Fixed sequential processing through all agents
3. **FullBroadcast**: Broadcast all messages to all agents (maximum communication)

## Output Structure

Experiment outputs are saved to `./artifacts/`:

```
artifacts/
├── education_exp_YYYYMMDD_HHMMSS.log
├── education_exp_results.json
├── science_exp_results.json
├── talent_exp_results.json
└── ablation_study_results.json
```

## Development

### Adding New Agents

```python
from ada_coalition.agents import BaseAgent, CapabilityProfile
import numpy as np

class CustomAgent(BaseAgent):
    def __init__(self, agent_id: str):
        profile = CapabilityProfile.create_profile({
            'reasoning': 0.9,
            'knowledge_retrieval': 0.7
        })
        super().__init__(agent_id, profile)
    
    def forward(self, input_data):
        # Custom processing logic
        return {'response': '...', 'confidence': 0.8}
```

### Adding New Domains

1. Create dataset loader in `datasets/`
2. Implement `get_task_batch()` and `get_requirement_vector()`
3. Create experiment script in `experiments/`
4. Add configuration file in `configs/`

## Citation

```bibtex
@inproceedings{adacoalition2027,
  title={AdaCoalition: A Domain-Agnostic Framework for Dynamic Multi-Agent Collaboration with Information-Theoretic Routing},
  booktitle={Proceedings of the AAAI Conference on Artificial Intelligence},
  year={2027}
}
```

## License

MIT License

## Contact

For questions or issues, please open an issue in the repository.
