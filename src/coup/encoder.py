import torch
import numpy as np
from src.coup.env import Card, Action, Phase

class InfoSetEncoder:
    def __init__(self, num_players: int = 2, max_history: int = 50):
        self.num_players = num_players
        self.max_history = max_history
        # Define vector size
        # Coins: num_players (scaled or capped)
        # My cards: 5 (counts of each card type in hand)
        # Revealed cards: num_players * 5 (counts of each card type revealed)
        # Phase: 6 (one-hot)
        # Current player: num_players (one-hot)
        # Acting player: num_players (one-hot)
        # Actor player: num_players (one-hot)
        # Target player: num_players (one-hot)
        # Pending action: 13 (one-hot)
        # Action history: max_history * 18 (one-hot for each action in history)
        
        self.vector_size = (
            num_players +        # coins
            5 +                  # my cards
            num_players * 5 +    # revealed cards
            6 +                  # phase
            num_players +        # current_player
            num_players +        # acting_player
            num_players +        # actor_player
            num_players +        # target_player
            13 +                 # pending_action (0-12 are primary/reactions)
            self.max_history * 18 # action history
        )

    def encode(self, obs: dict, player_idx: int) -> torch.Tensor:
        vec = []
        
        # Coins (capped at 12 and normalized)
        for i in range(self.num_players):
            vec.append(min(obs['player_coins'][i], 12) / 12.0)
            
        # My cards (only for player_idx)
        my_cards = [0] * 5
        for card in obs['player_cards'][player_idx]:
            my_cards[int(card)] += 1
        vec.extend(my_cards)
        
        # Revealed cards (all players)
        for i in range(self.num_players):
            revealed = [0] * 5
            for card in obs['player_revealed'][i]:
                revealed[int(card)] += 1
            vec.extend(revealed)
            
        # Phase (one-hot)
        phase_vec = [0] * 6
        phase_idx = list(Phase).index(obs['phase'])
        phase_vec[phase_idx] = 1
        vec.extend(phase_vec)
        
        # Current, Acting, Actor, Target (one-hot)
        for key in ['current_player', 'acting_player', 'actor_player', 'target_player']:
            p_vec = [0] * self.num_players
            val = obs.get(key)
            if val is not None:
                p_vec[val] = 1
            vec.extend(p_vec)
            
        # Pending Action (one-hot, 0-12)
        pending_vec = [0] * 13
        pa = obs.get('pending_action')
        if pa is not None and int(pa) < 13:
            pending_vec[int(pa)] = 1
        vec.extend(pending_vec)
        
        # Action history (one-hot, 18 actions per step)
        history = obs.get('action_history', [])
        recent_history = history[-self.max_history:]
        
        history_vec = []
        for act in recent_history:
            act_vec = [0] * 18
            act_vec[int(act)] = 1
            history_vec.extend(act_vec)
            
        pad_length = self.max_history - len(recent_history)
        if pad_length > 0:
            history_vec.extend([0] * (pad_length * 18))
            
        vec.extend(history_vec)
        
        return torch.tensor(vec, dtype=torch.float32)
