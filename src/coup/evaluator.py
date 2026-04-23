import torch
import numpy as np
from src.coup.env import CoupEnv, Action, Card, ACTION_TO_CARD
from src.coup.encoder import InfoSetEncoder
from src.coup.models import StrategyNet

class Evaluator:
    def __init__(self, strategy_net: StrategyNet, encoder: InfoSetEncoder, num_players: int = 2):
        self.strategy_net = strategy_net
        self.encoder = encoder
        self.num_players = num_players
        self.env = CoupEnv(num_players, num_cards=2, initial_coins=2)

    def play_against_heuristic(self, advantage_nets, num_games: int = 100, opponent_type: str = "random"):
        """Evaluates the AdvantageNet against a specific heuristic opponent."""
        wins = 0
        for _ in range(num_games):
            obs = self.env.reset()
            done = False
            while not done:
                acting_player = self.env.acting_player
                legal_actions = self.env.get_legal_actions(acting_player)
                
                if acting_player == 0: # AI player (AdvantageNet)
                    infoset = self.encoder.encode(obs, acting_player)
                    legal_mask = torch.zeros(18, dtype=torch.bool)
                    for a in legal_actions: legal_mask[int(a)] = True
                    with torch.no_grad():
                        advantages = advantage_nets[acting_player](infoset)
                    regrets = torch.clamp(advantages, min=0)
                    regrets[~legal_mask] = 0
                    if regrets.sum() > 0:
                        action = Action(torch.argmax(regrets).item())
                    else:
                        action = np.random.choice(legal_actions)
                else: # Heuristic player
                    action = self._get_heuristic_action(acting_player, legal_actions, opponent_type)
                
                obs, _, done, _ = self.env.step(action)
                
            if self.env.winner == 0:
                wins += 1
        return wins / num_games

    def _get_heuristic_action(self, player_idx, legal_actions, opponent_type):
        if opponent_type == "random":
            return np.random.choice(legal_actions)
            
        elif opponent_type == "greedy":
            # Always takes the most aggressive/lucrative action
            priority = {
                Action.COUP: 100, Action.ASSASSINATE: 90, Action.TAX: 80,
                Action.STEAL: 70, Action.FOREIGN_AID: 60, Action.INCOME: 50,
                Action.EXCHANGE: 40, Action.BLOCK_ASSASSINATION: 85,
                Action.BLOCK_STEAL_CAPTAIN: 84, Action.BLOCK_STEAL_AMBASSADOR: 83,
                Action.BLOCK_FOREIGN_AID: 82, Action.CHALLENGE: 10, Action.PASS: 0
            }
            return max(legal_actions, key=lambda a: priority.get(a, 0))
            
        elif opponent_type == "truthful":
            # Only claims characters it actually holds in its hand
            my_cards = self.env.players_cards[player_idx]
            truthful_actions = []
            for a in legal_actions:
                if a in ACTION_TO_CARD:
                    if ACTION_TO_CARD[a] in my_cards:
                        truthful_actions.append(a)
                else:
                    # Actions that don't require cards (Income, Pass, Coup, Lose Card)
                    truthful_actions.append(a)
            
            # Truthful bot assumes others are truthful too, so it rarely challenges
            if Action.CHALLENGE in truthful_actions and len(truthful_actions) > 1:
                truthful_actions.remove(Action.CHALLENGE)
                
            if not truthful_actions:
                truthful_actions = legal_actions # Fallback if forced
            return np.random.choice(truthful_actions)
            
        return np.random.choice(legal_actions)
