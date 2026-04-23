# Coup Self-Play via Deep CFR — Implementation Context

## What We're Building
A self-play AI agent that learns to play Coup by training a Deep Counterfactual Regret Minimization (Deep CFR) policy from scratch.

## Key Components
- **CoupEnv**: The game engine.
- **InfoSetEncoder**: Converts game state into a neural network input vector.
- **AdvantageNet**: Outputs scalar advantage (counterfactual regret) for each action.
- **StrategyNet**: Final policy trained via supervised learning.
- **CFRTrainer**: Core training loop with external-sampling game tree traversals.

## Game Rules Summary
- 5 character cards: Duke, Assassin, Captain, Ambassador, Contessa.
- Each player starts with 2 cards and 2 coins.
- Nested decision levels: Primary action, Reaction (block/challenge), Challenge the block.
