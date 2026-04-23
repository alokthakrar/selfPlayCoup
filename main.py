import sys
import torch
from src.coup.trainer import CFRTrainer
from src.coup.evaluator import Evaluator

def main():
    sys.setrecursionlimit(5000)
    print("Starting Deep CFR Training for Coup...")
    
    # Initialize Trainer (2 players, 2 cards each, 2 coins)
    trainer = CFRTrainer(num_players=2, num_cards=2, initial_coins=2)
    
    # Long Training configuration
    num_iterations = 100
    traversals_per_iter = 1000
    
    print(f"Running {num_iterations} iterations with {traversals_per_iter} traversals each. This will take a moment...")
    trainer.train(num_iterations=num_iterations, traversals_per_iter=traversals_per_iter)
    print("Training complete! Saving Blueprint model...")
    
    # Save the trained StrategyNet (Blueprint)
    torch.save(trainer.strategy_net.state_dict(), 'coup_blueprint.pt')
    
    # Evaluation Suite
    evaluator = Evaluator(trainer.strategy_net, trainer.encoder)
    print("\n--- Evaluation Suite (AdvantageNet vs Baselines) ---")
    
    wr_random = evaluator.play_against_heuristic(trainer.advantage_nets, num_games=500, opponent_type="random")
    print(f"Win Rate vs RANDOM Player:   {wr_random:.2%}")
    
    wr_truthful = evaluator.play_against_heuristic(trainer.advantage_nets, num_games=500, opponent_type="truthful")
    print(f"Win Rate vs TRUTHFUL Player: {wr_truthful:.2%}")
    
    wr_greedy = evaluator.play_against_heuristic(trainer.advantage_nets, num_games=500, opponent_type="greedy")
    print(f"Win Rate vs GREEDY Player:   {wr_greedy:.2%}")

if __name__ == "__main__":
    main()
