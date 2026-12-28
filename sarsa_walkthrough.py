"""Step through SARSA in the terminal, one move at a time."""

from gridworld import START, STEP_LIMIT, choose_action, q_update, step
from walkthrough_ui import Move, run


def episode_moves(q, rng, args, episode):
    """Yield each move; the walkthrough applies its update before resuming."""
    state = START
    action, roll = choose_action(q, state, rng, args.epsilon)
    for number in range(1, STEP_LIMIT + 1):
        next_state, reward, terminal = step(state, action)
        next_action, next_roll, next_value = None, None, None
        if not terminal:
            next_action, next_roll = choose_action(q, next_state, rng, args.epsilon)
            next_value = q[next_state][next_action]

        old_value = q[state][action]
        target, new_value = q_update(old_value, reward, next_value, args.alpha, args.gamma)
        yield Move(
            episode, number, state, action, roll, next_state, reward, terminal,
            next_value, old_value, target, new_value,
            next_action=next_action, next_roll=next_roll, carried_action=number > 1,
        )
        if terminal:
            break
        # The action sampled for the target is the action taken on the next move.
        state, action, roll = next_state, next_action, next_roll


def main():
    run("SARSA walkthrough", __doc__, episode_moves)


if __name__ == "__main__":
    main()
