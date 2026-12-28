"""Step through Q-learning in the terminal, one move at a time."""

from gridworld import START, STEP_LIMIT, choose_action, q_update, step
from walkthrough_ui import Move, run


def episode_moves(q, rng, args, episode):
    """Yield each move; the walkthrough applies its update before resuming."""
    state = START
    for number in range(1, STEP_LIMIT + 1):
        action, roll = choose_action(q, state, rng, args.epsilon)
        next_state, reward, terminal = step(state, action)
        next_value = None if terminal else max(q[next_state].values())
        old_value = q[state][action]
        target, new_value = q_update(old_value, reward, next_value, args.alpha, args.gamma)
        yield Move(
            episode, number, state, action, roll, next_state, reward, terminal,
            next_value, old_value, target, new_value,
        )
        if terminal:
            break
        state = next_state


def main():
    run("Q-learning walkthrough", __doc__, episode_moves)


if __name__ == "__main__":
    main()
