import numpy as np
from src.coup.env import CoupEnv, Action, Card, Phase

CARD_NAMES = {
    int(Card.DUKE): "Duke",
    int(Card.ASSASSIN): "Assassin",
    int(Card.CAPTAIN): "Captain",
    int(Card.AMBASSADOR): "Ambassador",
    int(Card.CONTESSA): "Contessa",
}

def print_state(env):
    print("\n" + "="*50)
    print(f"PHASE: {env.phase.name} | ACTING PLAYER: Player {env.acting_player}")
    if env.pending_action is not None:
        print(f"PENDING ACTION: {Action(env.pending_action).name}")
    print("-" * 50)
    
    for i in range(env.num_players):
        status = "ELIMINATED" if env.players_eliminated[i] else "ACTIVE"
        cards = [CARD_NAMES[int(c)] for c in env.players_cards[i]]
        revealed = [CARD_NAMES[int(c)] for c in env.players_revealed[i]]
        print(f"PLAYER {i} [{status}] | Coins: {env.players_coins[i]} | Hand: {cards} | Revealed: {revealed}")
    
    print("-" * 50)
    print(f"Deck Size: {len(env.deck)} cards remaining")
    
    if env.action_history:
        recent = [Action(a).name for a in env.action_history[-4:]]
        print(f"Recent History: {' -> '.join(recent)}")
    print("="*50)

def main():
    print("Starting 2-Player Hotseat Mode for Mechanics Testing...")
    
    env = CoupEnv(num_players=2, num_cards=2, initial_coins=2)
    
    print("\nConfiguration: 2 Cards per player, 2 starting coins.")
    
    env.reset()
    
    while env.winner is None:
        acting_player = env.acting_player
        legal_actions = env.get_legal_actions(acting_player)
        
        print_state(env)
            
        print(f"\nPlayer {acting_player}'s Turn! Legal Actions:")
        for i, action in enumerate(legal_actions):
            print(f"  {i}: {Action(action).name}")
            
        while True:
            try:
                choice = int(input(f"Player {acting_player}, choose an action number: "))
                if 0 <= choice < len(legal_actions):
                    chosen_action = legal_actions[choice]
                    break
                else:
                    print("Invalid choice. Try again.")
            except ValueError:
                print("Please enter a valid number.")
        
        print(f"\n>> Player {acting_player} chose to {Action(chosen_action).name}")
        env.step(chosen_action)

    print("\n" + "*"*50)
    print_state(env)
    print(f"GAME OVER! Player {env.winner} WINS!")
    print("*"*50)

if __name__ == "__main__":
    main()
