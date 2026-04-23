import torch
import torch.optim as optim
import torch.nn.functional as F
import numpy as np
from typing import List, Dict
from src.coup.env import CoupEnv, Action
from src.coup.encoder import InfoSetEncoder
from src.coup.models import AdvantageNet, StrategyNet
from src.coup.buffer import ReservoirBuffer

class CFRTrainer:
    def __init__(self, num_players: int = 2, num_cards: int = 2, initial_coins: int = 2):
        self.num_players = num_players
        self.env = CoupEnv(num_players, num_cards, initial_coins)
        self.encoder = InfoSetEncoder(num_players)
        
        input_size = self.encoder.vector_size
        output_size = 18 # Total number of actions
        
        self.advantage_nets = [AdvantageNet(input_size, output_size) for _ in range(num_players)]
        self.strategy_net = StrategyNet(input_size, output_size)
        
        self.advantage_optimizers = [optim.Adam(net.parameters(), lr=1e-3) for net in self.advantage_nets]
        self.strategy_optimizer = optim.Adam(self.strategy_net.parameters(), lr=1e-3)
        
        self.advantage_buffers = [ReservoirBuffer(capacity=1000000) for _ in range(num_players)]
        self.strategy_buffer = ReservoirBuffer(capacity=2000000)
        
        self.iteration = 0

    def train(self, num_iterations: int, traversals_per_iter: int):
        for t in range(num_iterations):
            self.iteration += 1
            for i in range(self.num_players):
                for _ in range(traversals_per_iter):
                    self.env.reset()
                    self._traverse(i)
            
            # Periodically train networks
            self._train_advantage_nets()
            self._train_strategy_net()
            print(f"Iteration {self.iteration} complete")

    def _traverse(self, traversing_player: int, depth: int = 0, reach_prob: float = 1.0) -> float:
        if self.env.winner is not None:
            # Reward: 1 for win, -1 for loss
            return 1.0 if self.env.winner == traversing_player else -1.0
        
        if depth > 100: # Safety break
            return 0.0
            
        acting_player = self.env.acting_player
        obs = self.env._get_obs()
        infoset = self.encoder.encode(obs, acting_player)
        legal_actions = self.env.get_legal_actions(acting_player)
        
        if not legal_actions:
            return 0.0

        legal_mask = torch.zeros(18, dtype=torch.bool)
        for a in legal_actions:
            legal_mask[int(a)] = True

        # Get current strategy
        if acting_player == traversing_player:
            with torch.no_grad():
                advantages = self.advantage_nets[traversing_player](infoset)
            regrets = torch.clamp(advantages, min=0)
            regrets[~legal_mask] = 0
            sum_regrets = regrets.sum()
            if sum_regrets > 0:
                strategy = regrets / sum_regrets
            else:
                strategy = torch.zeros(18)
                strategy[legal_mask] = 1.0 / len(legal_actions)
        else:
            with torch.no_grad():
                strategy = self.strategy_net.get_strategy(infoset, legal_mask)

        # Sample one action
        action_idx = torch.multinomial(strategy, 1).item()
        action = Action(action_idx)
        
        # Step environment
        state_before = self.env.get_state()
        self.env.step(action)
        
        # Outcome Sampling / External Sampling (One path)
        # We sample only one action, but for the traversing player, 
        # we can still estimate the values of all actions if we do it enough.
        # However, for true Deep CFR External Sampling, we typically visit all 
        # actions at the traversing player's node. 
        # To avoid the explosion, we will limit the "visit all" to only the top-level nodes 
        # or use a pure sampling approach where we only update the sampled action.
        
        # Pure Sampling Approach:
        val = self._traverse(traversing_player, depth + 1, reach_prob * strategy[action_idx].item())
        
        if acting_player == traversing_player:
            # Estimate action values: only the sampled action gets a non-zero update here?
            # Actually, standard Deep CFR Advantage training uses the difference between 
            # the sampled outcome and the expected value.
            
            # Simple approximation for advantage update:
            # We store (infoset, action, value) and train the net to predict these.
            action_values = torch.zeros(18)
            action_values[action_idx] = val
            
            # Store strategy sample for StrategyNet
            self.strategy_buffer.add((infoset, self.iteration, strategy))
            
            # Store "regret" sample: (value - expected_value)
            # In a single path, expected value is hard to estimate, so we use the AdvantageNet's current prediction
            with torch.no_grad():
                current_preds = self.advantage_nets[traversing_player](infoset)
            
            # Target regret: the sampled value for this action, minus the baseline
            target_regrets = current_preds.clone()
            target_regrets[action_idx] = val
            
            self.advantage_buffers[traversing_player].add((infoset, target_regrets))
        
        return val

    def _train_advantage_nets(self):
        for i in range(self.num_players):
            if len(self.advantage_buffers[i]) < 64:
                continue
            
            batch = self.advantage_buffers[i].sample(1024)
            infosets = torch.stack([x[0] for x in batch])
            target_regrets = torch.stack([x[1] for x in batch])
            
            self.advantage_optimizers[i].zero_grad()
            preds = self.advantage_nets[i](infosets)
            loss = F.mse_loss(preds, target_regrets)
            loss.backward()
            self.advantage_optimizers[i].step()

    def _train_strategy_net(self):
        if len(self.strategy_buffer) < 64:
            return
            
        batch = self.strategy_buffer.sample(1024)
        infosets = torch.stack([x[0] for x in batch])
        # Weighted by iteration t as per Deep CFR
        iters = torch.tensor([x[1] for x in batch], dtype=torch.float32)
        target_strategies = torch.stack([x[2] for x in batch])
        
        self.strategy_optimizer.zero_grad()
        logits = self.strategy_net(infosets)
        
        # Supervised learning: match the strategy (cross-entropy with soft targets)
        # log_softmax(logits) * target_strategy
        log_probs = F.log_softmax(logits, dim=-1)
        loss = -(target_strategies * log_probs).sum(dim=-1)
        weighted_loss = (loss * iters).mean()
        
        weighted_loss.backward()
        self.strategy_optimizer.step()
