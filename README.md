# Coup Self-Play via Deep CFR

An AI agent that learns to play Coup using Deep Counterfactual Regret Minimization (Deep CFR).

## Current Status
- **Game Engine**: Fully implemented for 2 players (expandable).
- **Deep CFR**: Implemented using Outcome Sampling for efficient training.
- **Evaluation**: AI currently achieves ~62% win rate against a random agent after only 10 iterations (1,000 traversals).

## Usage
1. Install dependencies: `pip install -r requirements.txt`
2. Run training and evaluation: `python3 main.py`

## Component Overview
- `src/coup/env.py`: Full state machine for Coup game logic.
- `src/coup/trainer.py`: Deep CFR training loop with Outcome Sampling.
- `src/coup/evaluator.py`: Logic for playing games against different agent types.
- `src/coup/models.py`: PyTorch implementations of Advantage and Strategy networks.
