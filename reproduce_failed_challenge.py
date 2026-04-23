from src.coup.env import CoupEnv, Action, Card, Phase

def test_failed_challenge():
    # Setup a game where Player 0 taxes and Player 1 challenges
    env = CoupEnv(num_players=2, num_cards=2, initial_coins=2)
    env.reset()
    
    # Force Player 0 to have a Duke
    env.players_cards[0] = [Card.DUKE, Card.CAPTAIN]
    env.players_cards[1] = [Card.CONTESSA, Card.ASSASSIN]
    
    print(f"Initial hands: P0:{env.players_cards[0]}, P1:{env.players_cards[1]}")
    
    # P0 Taxes (truthful)
    obs, reward, done, info = env.step(Action.TAX)
    print(f"P0 Taxes. Phase: {env.phase}")
    
    # P1 Challenges
    obs, reward, done, info = env.step(Action.CHALLENGE)
    print(f"P1 Challenges. Phase: {env.phase}, Acting: {env.acting_player}")
    
    # P0 must respond. They have [DUKE, CAPTAIN]. They are challenged on DUKE.
    # They pick DUKE to show.
    obs, reward, done, info = env.step(Action.LOSE_DUKE)
    print(f"P0 shows DUKE. Phase: {env.phase}, Acting: {env.acting_player}")
    
    # P1 must now lose a card
    print(f"Legal actions for P1: {[a.name for a in env.get_legal_actions(1)]}")
    obs, reward, done, info = env.step(Action.LOSE_CONTESSA)
    print(f"P1 reveals CONTESSA. Phase: {env.phase}, Acting: {env.acting_player}")
    print(f"P1 Hand: {env.players_cards[1]}, Revealed: {env.players_revealed[1]}")
    
    if Card.CONTESSA in env.players_revealed[1] and Card.CONTESSA not in env.players_cards[1]:
        print("SUCCESS: P1 lost the Contessa.")
    else:
        print("FAILURE: P1 did not lose the Contessa correctly.")

if __name__ == "__main__":
    test_failed_challenge()
