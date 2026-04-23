from src.coup.env import CoupEnv, Action, Card, Phase

def test_challenge():
    # Setup a game where Player 0 taxes and Player 1 challenges
    env = CoupEnv(num_players=2, num_cards=2, initial_coins=2)
    env.reset()
    
    # Force Player 0 to have a Duke for simplicity or not
    env.players_cards[0] = [Card.ASSASSIN, Card.CAPTAIN]
    env.players_cards[1] = [Card.CONTESSA, Card.DUKE]
    
    print(f"Initial hands: P0:{env.players_cards[0]}, P1:{env.players_cards[1]}")
    
    # P0 Taxes (bluffing)
    obs, reward, done, info = env.step(Action.TAX)
    print(f"P0 Taxes. Phase: {env.phase}")
    
    # P1 Challenges
    obs, reward, done, info = env.step(Action.CHALLENGE)
    print(f"P1 Challenges. Phase: {env.phase}, Acting: {env.acting_player}")
    
    # P0 must respond. They have [ASSASSIN, CAPTAIN]. They are challenged on DUKE.
    # They pick ASSASSIN to lose/show.
    obs, reward, done, info = env.step(Action.LOSE_ASSASSIN)
    print(f"P0 reveals ASSASSIN. Phase: {env.phase}, Acting: {env.acting_player}")
    print(f"P0 Hand: {env.players_cards[0]}, Revealed: {env.players_revealed[0]}")
    
    if Card.ASSASSIN in env.players_revealed[0] and Card.ASSASSIN not in env.players_cards[0]:
        print("SUCCESS: P0 lost the Assassin.")
    else:
        print("FAILURE: P0 did not lose the Assassin correctly.")

if __name__ == "__main__":
    test_challenge()
