# Generative Judge-Critic System for GRPO

## Overview

This enhancement adds a generative judge-critic pipeline to the GRPO training system. The system uses the same model in different roles (judge, critic, generator) to provide iterative feedback and refinement during training.

## Architecture

### Components

1. **GenerativeJudge**: Generates text judgements and reward scores for candidate rollouts
2. **PrincipledCritic**: Provides principled critiques based on different evaluation principles
3. **CoTGenerator**: Generates Chain-of-Thought reasoning about critic feedback
4. **GenerativeJudgeCriticSystem**: Orchestrates the full pipeline

### Training Flow

1. **Standard GRPO** (existing)
   - Generate M candidate continuations for each input
   - Compute rewards using reward metrics (BLEU, ROUGE, perplexity, etc.)
   - Apply policy gradient updates

2. **Judge Phase** (new)
   - Select best candidate based on reward metrics
   - Generate text judgement for the best candidate
   - Compute judgement reward score

3. **Critic Phase** (new)
   - Generate principled critiques for the best candidate
   - Each principle (coherence, creativity, structure, relevance, quality) provides a critique
   - Each critique includes both text and a score

4. **CoT Generation** (new)
   - Model generates Chain-of-Thought reasoning about the critiques
   - Reflects on how to improve based on feedback

5. **Final Generation** (new)
   - Generate final output with CoT context
   - Provides improved generation informed by reasoning

6. **Critic-Based GRPO** (new)
   - Use critique scores to compute new rewards
   - Apply additional policy gradient update with critic rewards
   - Combines with original GRPO loss

## Usage

Enable the generative judge-critic system in `train_run`:

```python
train_run(
    output_dir="output",
    use_grpo=True,
    use_generative_judge=True,  # Enable judge-critic system
    critic_principles=["coherence", "creativity", "structure", "relevance", "quality"],
    generative_judge_weight=0.3,  # Weight for critic-based GRPO loss
    # ... other parameters
)
```

## Principles

The critic evaluates generations based on different principles. Default principles:
- **coherence**: How coherent is the generation?
- **creativity**: How creative/varied is it?
- **structure**: How well-structured is it?
- **relevance**: How relevant to the context?
- **quality**: Overall quality

You can customize principles by passing `critic_principles` to `train_run`.

## Key Features

1. **Single Model, Multiple Roles**: The same model acts as:
   - Standard generator (GRPO)
   - Judge (evaluates candidates)
   - Critic (provides principled feedback)
   - CoT generator (reasons about feedback)

2. **Iterative Refinement**: The system generates → judges → critiques → reasons → generates again

3. **Principled Evaluation**: Critiques are based on specific principles, not just generic rewards

4. **Chain-of-Thought**: Model generates its own reasoning about feedback, enabling self-reflection

5. **Dual GRPO Updates**: 
   - Standard GRPO with reward metrics
   - Additional GRPO with critic-based rewards

## Implementation Details

### Judge Component
- Generates text judgements using prompt templates
- Computes reward scores based on model's confidence
- Selects best candidate from rollouts

### Critic Component
- Generates critiques for each principle
- Each critique includes text and score
- Principles are configurable

### CoT Generator
- Generates reasoning text about critiques
- Uses all critique scores in the prompt
- Creates context for final generation

### Integration
- Runs after standard GRPO step
- Uses same generated candidates
- Adds critic-based GRPO loss to total loss
- Logs judge and critic metrics

## Configuration

- `use_generative_judge`: Enable/disable the system
- `critic_principles`: List of principles for critique (default: coherence, creativity, structure, relevance, quality)
- `generative_judge_weight`: Weight for critic-based GRPO loss (default: 0.3)

## Logging

The system logs:
- `judge_critic_grpo_loss`: GRPO loss from critic rewards
- `judgement_reward`: Reward from judge evaluation
- `num_critiques`: Number of critiques generated
- `critique_{principle}_score`: Score for each principle

## Example Output

```
[Judge-Critic] Step 50: Judgement reward=-2.3456, Critiques=5, CoT length=45
```

This shows the system is working: judging candidates, generating critiques, and creating CoT reasoning.

