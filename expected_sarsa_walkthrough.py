"""Step through Expected SARSA and compare its target with SARSA and Q-learning."""

import random
from math import fsum

from gridworld import START, STEP_LIMIT, best_actions, choose_action, q_update, step
from walkthrough_ui import Move, run


def epsilon_greedy_probabilities(values, epsilon):
    """Use the same uniform exploration and greedy tie breaks as choose_action."""
    greedy = best_actions(values)
    exploration = epsilon / len(values)
    exploitation = (1 - epsilon) / len(greedy)
    return {
        action: exploration + (exploitation if action in greedy else 0)
        for action in values
    }


def target_details(values, probabilities, comparison_action, reward, gamma, expected, target):
    lines = [f"{'Action':<6}{'π(a)':>6}{'Q':>10}{'π(a)×Q':>11}"]
    for action, value in values.items():
        probability = probabilities[action]
        lines.append(f"{action:<6}{probability:>6.1%}{value:>+10.4g}{probability * value:>+11.4g}")
    sarsa_target = reward + gamma * values[comparison_action]
    q_learning_target = reward + gamma * max(values.values())
    lines.extend((
        f"T = r + γ × ({expected:+.5g}) = {target:+.5g}",
        f"SARSA sample ({comparison_action}) {sarsa_target:+.5g}",
        f"Q-learning target {q_learning_target:+.5g}",
    ))
    return tuple(lines)


def episode_moves(q, rng, args, episode):
    """Yield moves for the walkthrough to apply in order."""
    state = START
    # The illustration's sample must not change the agent's actual action stream.
    comparison_rng = random.Random(args.seed + episode)
    for number in range(1, STEP_LIMIT + 1):
        action, roll = choose_action(q, state, rng, args.epsilon)
        next_state, reward, terminal = step(state, action)
        old_value = q[state][action]

        if terminal:
            next_value = None
            target, new_value = q_update(old_value, reward, next_value, args.alpha, args.gamma)
            lines = (f"All three targets = r = {target:+.5g}",)
            weighted_actions = ()
        else:
            values = q[next_state]
            probabilities = epsilon_greedy_probabilities(values, args.epsilon)
            next_value = fsum(probabilities[next_action] * value for next_action, value in values.items())
            target, new_value = q_update(old_value, reward, next_value, args.alpha, args.gamma)
            comparison_action, _ = choose_action(q, next_state, comparison_rng, args.epsilon)
            lines = target_details(values, probabilities, comparison_action, reward, args.gamma, next_value, target)
            weighted_actions = tuple(next_action for next_action, weight in probabilities.items() if weight > 0)

        yield Move(
            episode, number, state, action, roll, next_state, reward, terminal,
            next_value, old_value, target, new_value,
            target_lines=lines, target_actions=weighted_actions,
        )
        if terminal:
            break
        state = next_state


def main():
    run("Expected SARSA walkthrough", __doc__, episode_moves, default_seed=123)


if __name__ == "__main__":
    main()
