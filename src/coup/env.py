import enum
import random
from typing import List, Tuple, Dict, Optional, Set
import numpy as np

class Card(enum.IntEnum):
    DUKE = 0
    ASSASSIN = 1
    CAPTAIN = 2
    AMBASSADOR = 3
    CONTESSA = 4

class Action(enum.IntEnum):
    INCOME = 0
    FOREIGN_AID = 1
    COUP = 2
    TAX = 3
    ASSASSINATE = 4
    STEAL = 5
    EXCHANGE = 6
    BLOCK_FOREIGN_AID = 7
    BLOCK_ASSASSINATION = 8
    BLOCK_STEAL_CAPTAIN = 9
    BLOCK_STEAL_AMBASSADOR = 10
    CHALLENGE = 11
    PASS = 12
    # For losing a card or choosing which to keep in exchange
    LOSE_DUKE = 13
    LOSE_ASSASSIN = 14
    LOSE_CAPTAIN = 15
    LOSE_AMBASSADOR = 16
    LOSE_CONTESSA = 17

class Phase(enum.Enum):
    START_TURN = 0
    REACTION = 1           # Others can challenge or block
    CHALLENGE_REACTION = 2 # If someone blocks, others can challenge the block
    CHALLENGE_RESPONSE = 3 # Player being challenged must reveal a card
    RESOLVE_LOSE_CARD = 4  # Someone lost a challenge or was couped/assassinated
    EXCHANGE_CHOICE = 5    # Ambassador choice

ACTION_TO_CARD = {
    Action.TAX: Card.DUKE,
    Action.ASSASSINATE: Card.ASSASSIN,
    Action.STEAL: Card.CAPTAIN,
    Action.EXCHANGE: Card.AMBASSADOR,
    Action.BLOCK_ASSASSINATION: Card.CONTESSA,
    Action.BLOCK_STEAL_CAPTAIN: Card.CAPTAIN,
    Action.BLOCK_STEAL_AMBASSADOR: Card.AMBASSADOR,
    Action.BLOCK_FOREIGN_AID: Card.DUKE,
}

LOSE_ACTION_TO_CARD = {
    Action.LOSE_DUKE: Card.DUKE,
    Action.LOSE_ASSASSIN: Card.ASSASSIN,
    Action.LOSE_CAPTAIN: Card.CAPTAIN,
    Action.LOSE_AMBASSADOR: Card.AMBASSADOR,
    Action.LOSE_CONTESSA: Card.CONTESSA,
}

class CoupEnv:
    def __init__(self, num_players: int = 2, num_cards: int = 2, initial_coins: int = 2):
        self.num_players = num_players
        self.num_cards = num_cards
        self.initial_coins = initial_coins
        self.reset()

    def reset(self):
        self.deck = [Card(c) for c in range(5) for _ in range(3)]
        random.shuffle(self.deck)
        
        self.players_cards = []
        for _ in range(self.num_players):
            cards = []
            for _ in range(self.num_cards):
                cards.append(self.deck.pop())
            self.players_cards.append(cards)
            
        self.players_coins = [self.initial_coins] * self.num_players
        self.players_revealed = [[] for _ in range(self.num_players)]
        self.players_eliminated = [False] * self.num_players
        
        self.current_player = 0
        self.phase = Phase.START_TURN
        
        # State for resolving actions
        self.pending_action = None
        self.target_player = None
        self.actor_player = None
        self.acting_player = 0
        
        self.challenger_idx = None
        self.challenged_player = None
        self.challenged_card = None
        
        self.winner = None
        self.action_history = []
        
        return self._get_obs()

    def _get_obs(self):
        return {
            "player_cards": [list(c) for c in self.players_cards],
            "player_coins": list(self.players_coins),
            "player_revealed": [list(c) for c in self.players_revealed],
            "current_player": self.current_player,
            "acting_player": self.acting_player,
            "phase": self.phase,
            "pending_action": self.pending_action,
            "target_player": self.target_player,
            "actor_player": self.actor_player,
            "eliminated": list(self.players_eliminated),
            "challenger_idx": self.challenger_idx,
            "challenged_player": self.challenged_player,
            "challenged_card": self.challenged_card,
            "winner": self.winner,
            "action_history": list(self.action_history)
        }

    def get_legal_actions(self, player_idx: int) -> List[Action]:
        if self.players_eliminated[player_idx] or player_idx != self.acting_player:
            return []

        if self.phase == Phase.START_TURN:
            actions = [Action.INCOME, Action.FOREIGN_AID]
            if self.players_coins[player_idx] >= 7:
                actions.append(Action.COUP)
            if self.players_coins[player_idx] < 10:
                actions.extend([Action.TAX, Action.EXCHANGE])
                if self.players_coins[player_idx] >= 3:
                    actions.append(Action.ASSASSINATE)
                actions.append(Action.STEAL)
            else:
                return [Action.COUP]
            return actions

        if self.phase == Phase.REACTION:
            actions = [Action.PASS]
            if self.pending_action in [Action.TAX, Action.ASSASSINATE, Action.STEAL, Action.EXCHANGE]:
                actions.append(Action.CHALLENGE)
            if self.pending_action == Action.FOREIGN_AID:
                actions.append(Action.BLOCK_FOREIGN_AID)
            elif self.pending_action == Action.ASSASSINATE and player_idx == self.target_player:
                actions.append(Action.BLOCK_ASSASSINATION)
            elif self.pending_action == Action.STEAL and player_idx == self.target_player:
                actions.append(Action.BLOCK_STEAL_CAPTAIN)
                actions.append(Action.BLOCK_STEAL_AMBASSADOR)
            return actions

        if self.phase == Phase.CHALLENGE_REACTION:
            return [Action.PASS, Action.CHALLENGE]

        if self.phase == Phase.CHALLENGE_RESPONSE:
            return [self._card_to_lose_action(c) for c in self.players_cards[player_idx]]

        if self.phase == Phase.RESOLVE_LOSE_CARD:
            return [self._card_to_lose_action(c) for c in self.players_cards[player_idx]]

        if self.phase == Phase.EXCHANGE_CHOICE:
            return [self._card_to_lose_action(c) for c in self.players_cards[player_idx]]

        return []

    def _card_to_lose_action(self, card: Card) -> Action:
        return Action(Action.LOSE_DUKE + int(card))

    def step(self, action: Action):
        if action not in self.get_legal_actions(self.acting_player):
            raise ValueError(f"Illegal action {action} for player {self.acting_player} in phase {self.phase}")

        self.action_history.append(action)

        if self.phase == Phase.START_TURN:
            self._handle_start_turn(action)
        elif self.phase == Phase.REACTION:
            self._handle_reaction(action)
        elif self.phase == Phase.CHALLENGE_REACTION:
            self._handle_challenge_reaction(action)
        elif self.phase == Phase.CHALLENGE_RESPONSE:
            self._handle_challenge_response(action)
        elif self.phase == Phase.RESOLVE_LOSE_CARD:
            self._handle_lose_card(action)
        elif self.phase == Phase.EXCHANGE_CHOICE:
            self._handle_exchange_choice(action)

        self._check_winner()
        return self._get_obs(), 0, self.winner is not None, {}

    def _handle_start_turn(self, action: Action):
        self.actor_player = self.current_player
        self.pending_action = action
        
        if action == Action.INCOME:
            self.players_coins[self.current_player] += 1
            self._next_turn()
        elif action == Action.COUP:
            self.players_coins[self.current_player] -= 7
            self.target_player = (self.current_player + 1) % self.num_players
            self.phase = Phase.RESOLVE_LOSE_CARD
            self.acting_player = self.target_player
        elif action in [Action.FOREIGN_AID, Action.TAX, Action.ASSASSINATE, Action.STEAL, Action.EXCHANGE]:
            if action == Action.ASSASSINATE:
                self.players_coins[self.current_player] -= 3
            self.target_player = (self.current_player + 1) % self.num_players
            self.phase = Phase.REACTION
            self.acting_player = (self.current_player + 1) % self.num_players
        else:
            raise ValueError("Invalid start turn action")

    def _handle_reaction(self, action: Action):
        if action == Action.PASS:
            print(f"Player {self.acting_player} passed.")
            self._resolve_pending_action()
        elif action == Action.CHALLENGE:
            print(f"Player {self.acting_player} CHALLENGED Player {self.actor_player}!")
            self.challenger_idx = self.acting_player
            self.challenged_player = self.actor_player
            self.challenged_card = ACTION_TO_CARD[self.pending_action]
            self.phase = Phase.CHALLENGE_RESPONSE
            self.acting_player = self.challenged_player
        elif action in [Action.BLOCK_FOREIGN_AID, Action.BLOCK_ASSASSINATION, Action.BLOCK_STEAL_CAPTAIN, Action.BLOCK_STEAL_AMBASSADOR]:
            print(f"Player {self.acting_player} BLOCKED with {action.name}!")
            self.pending_block = action
            self.blocker_idx = self.acting_player
            self.phase = Phase.CHALLENGE_REACTION
            self.acting_player = self.actor_player
        else:
            raise ValueError("Invalid reaction action")

    def _handle_challenge_reaction(self, action: Action):
        if action == Action.PASS:
            print(f"Player {self.acting_player} passed (Block succeeds).")
            self.pending_action = None
            self._next_turn()
        elif action == Action.CHALLENGE:
            print(f"Player {self.acting_player} CHALLENGED the block by Player {self.blocker_idx}!")
            self.challenger_idx = self.acting_player
            self.challenged_player = self.blocker_idx
            self.challenged_card = ACTION_TO_CARD[self.pending_block]
            self.phase = Phase.CHALLENGE_RESPONSE
            self.acting_player = self.challenged_player

    def _handle_challenge_response(self, action: Action):
        revealed_card = LOSE_ACTION_TO_CARD[action]
        if revealed_card == self.challenged_card:
            print(f"Challenge Failed! Player {self.challenged_player} showed {revealed_card.name} and draws a new card.")
            # Actor had the card, challenge fails
            self.players_cards[self.challenged_player].remove(revealed_card)
            self.deck.append(revealed_card)
            random.shuffle(self.deck)
            self.players_cards[self.challenged_player].append(self.deck.pop())
            
            # Challenger loses a card
            self.phase = Phase.RESOLVE_LOSE_CARD
            self.acting_player = self.challenger_idx
            print(f"Player {self.acting_player} must now lose a card for the failed challenge.")
            
            self.after_lose_phase = "RESOLVE_PENDING" if self.challenged_player == self.actor_player else "FINISH_TURN"
        else:
            print(f"Challenge Successful! Player {self.challenged_player} bluffed and loses {revealed_card.name}.")
            # Actor didn't have the card, challenge succeeds
            self.players_cards[self.challenged_player].remove(revealed_card)
            self.players_revealed[self.challenged_player].append(revealed_card)
            
            if self.challenged_player == self.actor_player:
                # Primary action fails
                self.pending_action = None
                self._next_turn()
            else:
                # Block failed, primary action succeeds
                self._resolve_pending_action()

    def _handle_lose_card(self, action: Action):
        card = LOSE_ACTION_TO_CARD[action]
        print(f"Player {self.acting_player} loses {card.name}.")
        self.players_cards[self.acting_player].remove(card)
        self.players_revealed[self.acting_player].append(card)
        
        if hasattr(self, 'after_lose_phase'):
            if self.after_lose_phase == "RESOLVE_PENDING":
                del self.after_lose_phase
                self._resolve_pending_action()
            elif self.after_lose_phase == "FINISH_TURN":
                del self.after_lose_phase
                self._next_turn()
        else:
            self._next_turn()

    def _resolve_pending_action(self):
        if self.pending_action == Action.FOREIGN_AID:
            self.players_coins[self.actor_player] += 2
        elif self.pending_action == Action.TAX:
            self.players_coins[self.actor_player] += 3
        elif self.pending_action == Action.STEAL:
            amount = min(self.players_coins[self.target_player], 2)
            self.players_coins[self.target_player] -= amount
            self.players_coins[self.actor_player] += amount
        elif self.pending_action == Action.ASSASSINATE:
            self.phase = Phase.RESOLVE_LOSE_CARD
            self.acting_player = self.target_player
            return # Don't next_turn yet
        elif self.pending_action == Action.EXCHANGE:
            # Draw 2 cards
            self.players_cards[self.actor_player].extend([self.deck.pop(), self.deck.pop()])
            self.phase = Phase.EXCHANGE_CHOICE
            self.acting_player = self.actor_player
            self.exchange_count = 0
            return
            
        self._next_turn()

    def _handle_exchange_choice(self, action: Action):
        card = LOSE_ACTION_TO_CARD[action]
        self.players_cards[self.actor_player].remove(card)
        self.deck.append(card)
        random.shuffle(self.deck)
        self.exchange_count += 1
        
        if self.exchange_count == 2:
            self._next_turn()

    def _next_turn(self):
        self.pending_action = None
        self.target_player = None
        self.actor_player = None
        self.phase = Phase.START_TURN
        
        while True:
            self.current_player = (self.current_player + 1) % self.num_players
            if not self.players_eliminated[self.current_player]:
                break
        self.acting_player = self.current_player

    def get_state(self):
        return {
            "deck": list(self.deck),
            "players_cards": [list(c) for c in self.players_cards],
            "players_coins": list(self.players_coins),
            "players_revealed": [list(c) for c in self.players_revealed],
            "players_eliminated": list(self.players_eliminated),
            "current_player": self.current_player,
            "phase": self.phase,
            "pending_action": self.pending_action,
            "target_player": self.target_player,
            "actor_player": self.actor_player,
            "acting_player": self.acting_player,
            "challenger_idx": self.challenger_idx,
            "challenged_player": self.challenged_player,
            "challenged_card": self.challenged_card,
            "winner": self.winner,
            "pending_block": getattr(self, 'pending_block', None),
            "blocker_idx": getattr(self, 'blocker_idx', None),
            "exchange_count": getattr(self, 'exchange_count', None),
            "after_lose_phase": getattr(self, 'after_lose_phase', None),
            "action_history": list(self.action_history)
        }

    def load_state(self, state):
        self.deck = list(state["deck"])
        self.players_cards = [list(c) for c in state["players_cards"]]
        self.players_coins = list(state["players_coins"])
        self.players_revealed = [list(c) for c in state["players_revealed"]]
        self.players_eliminated = list(state["players_eliminated"])
        self.current_player = state["current_player"]
        self.phase = state["phase"]
        self.pending_action = state["pending_action"]
        self.target_player = state["target_player"]
        self.actor_player = state["actor_player"]
        self.acting_player = state["acting_player"]
        self.challenger_idx = state["challenger_idx"]
        self.challenged_player = state["challenged_player"]
        self.challenged_card = state["challenged_card"]
        self.winner = state["winner"]
        if state.get("pending_block") is not None: self.pending_block = state["pending_block"]
        if state.get("blocker_idx") is not None: self.blocker_idx = state["blocker_idx"]
        if state.get("exchange_count") is not None: self.exchange_count = state["exchange_count"]
        if state.get("after_lose_phase") is not None: self.after_lose_phase = state["after_lose_phase"]
        if "action_history" in state: self.action_history = list(state["action_history"])

    def _check_winner(self):
        for i in range(self.num_players):
            if len(self.players_cards[i]) == 0:
                self.players_eliminated[i] = True
        
        alive = [i for i, elim in enumerate(self.players_eliminated) if not elim]
        if len(alive) == 1:
            self.winner = alive[0]
