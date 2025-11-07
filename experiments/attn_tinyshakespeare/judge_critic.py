"""
Generative Judge-Critic System for GRPO Training

This module implements:
1. Judge: Generates text judgements + rewards for best candidate rollout
2. Critic: Provides principled critiques based on different principles
3. CoT Generation: Model generates its own Chain-of-Thought about critic feedback
4. Iterative refinement with feedback loops
"""

import torch
import torch.nn.functional as F
from typing import Dict, List, Tuple, Optional, Callable, Union
import random
import math


class GenerativeJudge:
    """
    Judge component that generates text judgements and rewards for candidate rollouts.
    Uses the same model but prompts it to act as a judge.
    """
    
    def __init__(self, model: torch.nn.Module, tokenizer, device: torch.device,
                 judge_prompt_template: str = "Judge the following generation:\n\nGeneration: {generation}\n\nJudgement: ",
                 max_judgement_length: int = 50):
        self.model = model
        self.tokenizer = tokenizer
        self.device = device
        self.judge_prompt_template = judge_prompt_template
        self.max_judgement_length = max_judgement_length
    
    def generate_judgement(self, input_ids: torch.Tensor, generated_ids: torch.Tensor) -> Tuple[str, float]:
        """
        Generate a text judgement and reward score for a generated sequence.
        
        Args:
            input_ids: [1, T_in] input context (single batch)
            generated_ids: [T_gen] generated sequence (single candidate) or [1, T_gen]
        
        Returns:
            (judgement_text, reward_score)
        """
        # Handle tensor dimensions
        if generated_ids.dim() == 2:
            generated_ids = generated_ids[0]
        generated_ids_cpu = generated_ids.cpu() if generated_ids.device.type != 'cpu' else generated_ids
        
        # Decode the generated text
        generated_text = self.tokenizer.decode(generated_ids_cpu)
        
        # Create judge prompt
        prompt = self.judge_prompt_template.format(generation=generated_text)
        prompt_ids = self.tokenizer.encode(prompt)
        prompt_tensor = torch.tensor([prompt_ids], device=self.device, dtype=torch.long)
        
        # Truncate if too long
        max_ctx = getattr(self.model, 'block_size', 256)
        if prompt_tensor.size(1) > max_ctx - self.max_judgement_length:
            prompt_tensor = prompt_tensor[:, -(max_ctx - self.max_judgement_length):]
        
        # Generate judgement
        self.model.eval()
        judgement_ids = []
        current = prompt_tensor
        
        with torch.no_grad():
            for _ in range(self.max_judgement_length):
                if current.size(1) >= max_ctx:
                    current = current[:, -max_ctx + 1:]
                
                logits, _ = self.model(current, None)
                next_logits = logits[:, -1, :] / 1.0  # temperature = 1.0
                probs = F.softmax(next_logits, dim=-1)
                next_token = torch.multinomial(probs, num_samples=1)  # [B, 1]
                
                judgement_ids.append(next_token[0, 0].item())
                current = torch.cat([current, next_token], dim=1)
        
        judgement_tensor = torch.tensor(judgement_ids, device=self.device)
        judgement_text = self.tokenizer.decode(judgement_tensor.cpu())
        
        # Compute reward from judgement (simple heuristic: use model's own logprob)
        # In practice, this could be more sophisticated
        full_seq = torch.cat([prompt_tensor, torch.tensor([judgement_ids], device=self.device)], dim=1)
        if full_seq.size(1) > max_ctx:
            full_seq = full_seq[:, -max_ctx:]
        
        with torch.no_grad():
            logits, _ = self.model(full_seq, None)
            log_probs = F.log_softmax(logits[:, -len(judgement_ids):, :], dim=-1)
            # Use average logprob as reward signal
            reward = log_probs.mean().item()
        
        return judgement_text, reward
    
    def judge_best_candidate(self, input_ids: torch.Tensor, all_generated: torch.Tensor,
                             rewards: torch.Tensor) -> Tuple[torch.Tensor, str, float]:
        """
        Judge the best candidate from a group and generate judgement.
        
        Args:
            input_ids: [B, T_in] input contexts
            all_generated: [B, M, T_gen] M candidates per input
            rewards: [B, M] rewards for each candidate
        
        Returns:
            (best_generated, judgement_text, judgement_reward)
            best_generated: [B, T_gen] best candidate for each input
        """
        B, M, T_gen = all_generated.size()
        best_indices = rewards.argmax(dim=1)  # [B] - index of best candidate per input
        
        best_generated = torch.zeros(B, T_gen, device=all_generated.device, dtype=torch.long)
        judgements = []
        judgement_rewards = []
        
        for b in range(B):
            best_idx = best_indices[b].item()
            best_candidate = all_generated[b, best_idx]  # [T_gen]
            best_generated[b] = best_candidate
            
            # Generate judgement for this best candidate
            input_b = input_ids[b:b+1]
            judgement_text, judgement_reward = self.generate_judgement(input_b, best_candidate)
            judgements.append(judgement_text)
            judgement_rewards.append(judgement_reward)
        
        # For simplicity, return average judgement text and reward
        avg_judgement = " ".join(judgements[:3])  # Take first few for brevity
        avg_reward = sum(judgement_rewards) / len(judgement_rewards) if judgement_rewards else 0.0
        
        return best_generated, avg_judgement, avg_reward


class PrincipledCritic:
    """
    Critic component that provides principled critiques based on different evaluation principles.
    Each principle evaluates the generation from a specific perspective.
    """
    
    def __init__(self, model: torch.nn.Module, tokenizer, device: torch.device,
                 principles: Optional[List[str]] = None):
        self.model = model
        self.tokenizer = tokenizer
        self.device = device
        
        # Default principles (can be customized)
        self.principles = principles or [
            "coherence",  # How coherent is the generation?
            "creativity",  # How creative/varied is it?
            "structure",  # How well-structured is it?
            "relevance",  # How relevant to the context?
            "quality",    # Overall quality
        ]
        
        # Principle-specific prompt templates
        self.prompt_templates = {
            "coherence": "Evaluate coherence: {generation}\n\nCoherence critique: ",
            "creativity": "Evaluate creativity: {generation}\n\nCreativity critique: ",
            "structure": "Evaluate structure: {generation}\n\nStructure critique: ",
            "relevance": "Evaluate relevance: {generation}\n\nRelevance critique: ",
            "quality": "Evaluate overall quality: {generation}\n\nQuality critique: ",
        }
    
    def generate_critique(self, input_ids: torch.Tensor, generated_ids: torch.Tensor,
                          principle: str, max_length: int = 40) -> Tuple[str, float]:
        """
        Generate a critique based on a specific principle.
        
        Args:
            input_ids: [1, T_in] input context (single batch)
            generated_ids: [T_gen] generated sequence (single candidate) or [1, T_gen]
            principle: Principle to evaluate (e.g., "coherence", "creativity")
            max_length: Maximum length of critique
        
        Returns:
            (critique_text, critique_score)
        """
        # Handle tensor dimensions
        if generated_ids.dim() == 2:
            generated_ids = generated_ids[0]
        generated_ids_cpu = generated_ids.cpu() if generated_ids.device.type != 'cpu' else generated_ids
        
        generated_text = self.tokenizer.decode(generated_ids_cpu)
        template = self.prompt_templates.get(principle, "Evaluate {principle}: {generation}\n\nCritique: ")
        prompt = template.format(principle=principle, generation=generated_text)
        
        prompt_ids = self.tokenizer.encode(prompt)
        prompt_tensor = torch.tensor([prompt_ids], device=self.device, dtype=torch.long)
        
        max_ctx = getattr(self.model, 'block_size', 256)
        if prompt_tensor.size(1) > max_ctx - max_length:
            prompt_tensor = prompt_tensor[:, -(max_ctx - max_length):]
        
        # Generate critique
        self.model.eval()
        critique_ids = []
        current = prompt_tensor
        
        with torch.no_grad():
            for _ in range(max_length):
                if current.size(1) >= max_ctx:
                    current = current[:, -max_ctx + 1:]
                
                logits, _ = self.model(current, None)
                next_logits = logits[:, -1, :] / 1.0
                probs = F.softmax(next_logits, dim=-1)
                next_token = torch.multinomial(probs, num_samples=1)
                
                critique_ids.append(next_token[0, 0].item())
                current = torch.cat([current, next_token], dim=1)
        
        critique_tensor = torch.tensor(critique_ids, device=self.device)
        critique_text = self.tokenizer.decode(critique_tensor.cpu())
        
        # Compute critique score (model's confidence in critique)
        full_seq = torch.cat([prompt_tensor, torch.tensor([critique_ids], device=self.device)], dim=1)
        if full_seq.size(1) > max_ctx:
            full_seq = full_seq[:, -max_ctx:]
        
        with torch.no_grad():
            logits, _ = self.model(full_seq, None)
            log_probs = F.log_softmax(logits[:, -len(critique_ids):, :], dim=-1)
            score = log_probs.mean().item()
        
        return critique_text, score
    
    def critique_all_principles(self, input_ids: torch.Tensor, generated_ids: torch.Tensor) -> Dict[str, Tuple[str, float]]:
        """
        Generate critiques for all principles.
        
        Args:
            input_ids: [B, T_in] input context
            generated_ids: [T_gen] generated sequence
        
        Returns:
            Dict mapping principle -> (critique_text, critique_score)
        """
        critiques = {}
        for principle in self.principles:
            critique_text, critique_score = self.generate_critique(input_ids, generated_ids, principle)
            critiques[principle] = (critique_text, critique_score)
        return critiques


class CoTGenerator:
    """
    Chain-of-Thought generator that makes the model reason about critic feedback.
    """
    
    def __init__(self, model: torch.nn.Module, tokenizer, device: torch.device,
                 cot_prompt_template: str = "Given the following critiques:\n\n{critiques}\n\nReason about how to improve:\n\n"):
        self.model = model
        self.tokenizer = tokenizer
        self.device = device
        self.cot_prompt_template = cot_prompt_template
    
    def generate_cot(self, critiques: Dict[str, Tuple[str, float]], max_length: int = 60) -> str:
        """
        Generate Chain-of-Thought reasoning about critic feedback.
        
        Args:
            critiques: Dict mapping principle -> (critique_text, critique_score)
            max_length: Maximum length of CoT generation
        
        Returns:
            CoT reasoning text
        """
        # Format critiques into prompt
        critique_texts = []
        for principle, (text, score) in critiques.items():
            critique_texts.append(f"{principle.capitalize()}: {text} (score: {score:.3f})")
        
        critiques_str = "\n".join(critique_texts)
        prompt = self.cot_prompt_template.format(critiques=critiques_str)
        
        prompt_ids = self.tokenizer.encode(prompt)
        prompt_tensor = torch.tensor([prompt_ids], device=self.device, dtype=torch.long)
        
        max_ctx = getattr(self.model, 'block_size', 256)
        if prompt_tensor.size(1) > max_ctx - max_length:
            prompt_tensor = prompt_tensor[:, -(max_ctx - max_length):]
        
        # Generate CoT
        self.model.eval()
        cot_ids = []
        current = prompt_tensor
        
        with torch.no_grad():
            for _ in range(max_length):
                if current.size(1) >= max_ctx:
                    current = current[:, -max_ctx + 1:]
                
                logits, _ = self.model(current, None)
                next_logits = logits[:, -1, :] / 1.0
                probs = F.softmax(next_logits, dim=-1)
                next_token = torch.multinomial(probs, num_samples=1)
                
                cot_ids.append(next_token[0, 0].item())
                current = torch.cat([current, next_token], dim=1)
        
        cot_tensor = torch.tensor(cot_ids, device=self.device)
        cot_text = self.tokenizer.decode(cot_tensor.cpu())
        return cot_text
    
    def generate_with_cot_context(self, input_ids: torch.Tensor, cot_text: str,
                                 generation_length: int) -> torch.Tensor:
        """
        Generate final output with CoT context.
        
        Args:
            input_ids: [B, T_in] original input
            cot_text: CoT reasoning text
            generation_length: Length of final generation
        
        Returns:
            [B, generation_length] final generated sequences
        """
        # Combine input + CoT context
        cot_ids = self.tokenizer.encode(cot_text)
        cot_tensor = torch.tensor([cot_ids], device=self.device, dtype=torch.long)
        
        # Combine with input (truncate if needed)
        max_ctx = getattr(self.model, 'block_size', 256)
        combined = torch.cat([input_ids, cot_tensor], dim=1)
        if combined.size(1) > max_ctx - generation_length:
            # Keep input and truncate CoT if needed
            input_len = input_ids.size(1)
            max_cot_len = max_ctx - input_len - generation_length
            if max_cot_len > 0:
                combined = torch.cat([input_ids, cot_tensor[:, -max_cot_len:]], dim=1)
            else:
                combined = input_ids[:, -max_ctx + generation_length:]
        
        # Generate with CoT context
        self.model.eval()
        B = input_ids.size(0)
        generated = []
        current = combined
        
        with torch.no_grad():
            for _ in range(generation_length):
                if current.size(1) >= max_ctx:
                    current = current[:, -max_ctx + 1:]
                
                logits, _ = self.model(current, None)
                next_logits = logits[:, -1, :] / 1.0
                probs = F.softmax(next_logits, dim=-1)
                next_token = torch.multinomial(probs, num_samples=1)  # [B, 1]
                
                generated.append(next_token)
                current = torch.cat([current, next_token], dim=1)
        
        return torch.cat(generated, dim=1)  # [B, generation_length]


class GenerativeJudgeCriticSystem:
    """
    Complete system combining Judge, Critic, and CoT generation.
    """
    
    def __init__(self, model: torch.nn.Module, tokenizer, device: torch.device,
                 principles: Optional[List[str]] = None):
        self.model = model
        self.tokenizer = tokenizer
        self.device = device
        
        self.judge = GenerativeJudge(model, tokenizer, device)
        self.critic = PrincipledCritic(model, tokenizer, device, principles)
        self.cot_generator = CoTGenerator(model, tokenizer, device)
    
    def process_candidates(self, input_ids: torch.Tensor, all_generated: torch.Tensor,
                          rewards: torch.Tensor) -> Dict[str, any]:
        """
        Full pipeline: Judge -> Critic -> CoT -> Final Generation
        
        Args:
            input_ids: [B, T_in] input contexts
            all_generated: [B, M, T_gen] candidate generations
            rewards: [B, M] rewards for each candidate
        
        Returns:
            Dict with:
            - best_generated: [B, T_gen] best candidate
            - judgement: str
            - judgement_reward: float
            - critiques: Dict[str, Tuple[str, float]]
            - cot_text: str
            - final_generated: [B, T_gen] final generation with CoT
        """
        # Step 1: Judge best candidate
        best_generated, judgement, judgement_reward = self.judge.judge_best_candidate(
            input_ids, all_generated, rewards
        )
        
        # Step 2: Critic provides principled critiques
        # Use first batch item for critique (can be extended to batch)
        input_b = input_ids[0:1]
        best_candidate = best_generated[0:1]
        critiques = self.critic.critique_all_principles(input_b, best_candidate[0])
        
        # Step 3: Generate CoT about critiques
        cot_text = self.cot_generator.generate_cot(critiques)
        
        # Step 4: Generate final output with CoT context
        gen_len = best_generated.size(1)
        final_generated = self.cot_generator.generate_with_cot_context(
            input_ids, cot_text, gen_len
        )
        
        return {
            "best_generated": best_generated,
            "judgement": judgement,
            "judgement_reward": judgement_reward,
            "critiques": critiques,
            "cot_text": cot_text,
            "final_generated": final_generated,
        }

