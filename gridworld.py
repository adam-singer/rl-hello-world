"""Learn to navigate a tiny grid with tabular Q-learning."""

import argparse
import random
from collections import Counter, deque
from dataclasses import dataclass


GRID = (
    "...G",
    ".##.",
    ".X..",
    "S...",
)
ACTIONS = {"up": (-1, 0), "right": (0, 1), "down": (1, 0), "left": (0, -1)}
ACTION_NAMES = tuple(ACTIONS)
ARROWS = dict(zip(ACTIONS, "↑→↓←"))
REWARDS = {"G": 1.0, "X": -1.0}
STEP_REWARD = -0.04
STEP_LIMIT = 60
EVAL_EPISODES = 100
STATES = {
    (row, col): tile
    for row, line in enumerate(GRID)
    for col, tile in enumerate(line)
    if tile != "#"
}
START = next(state for state, tile in STATES.items() if tile == "S")


@dataclass(frozen=True)
class Transition:
    state: tuple[int, int]
    action: str
    reward: float
    next_state: tuple[int, int]
    terminal: str | None


def step(state, action):
    """Return the next state, reward, and terminal tile (or None)."""
    row, col = state
    dr, dc = ACTIONS[action]
    candidate = (row + dr, col + dc)
    next_state = candidate if candidate in STATES else state
    tile = STATES[next_state]
    if tile in REWARDS:
        return next_state, REWARDS[tile], tile
    return next_state, STEP_REWARD, None


def goal_route():
    """Find a shortest safe route using the same transitions as gridworld."""
    queue = deque([(START, ())])
    seen = {START}
    while queue:
        state, path = queue.popleft()
        if len(path) == STEP_LIMIT:
            continue
        for action in ACTION_NAMES:
            next_state, reward, terminal = step(state, action)
            if terminal == "X" or next_state in seen:
                continue
            next_path = path + (Transition(state, action, reward, next_state, terminal),)
            if terminal == "G":
                return next_path
            seen.add(next_state)
            queue.append((next_state, next_path))
    return ()


def best_actions(values):
    best = max(values.values())
    return [action for action, value in values.items() if value == best]


def new_q_table():
    return {
        state: dict.fromkeys(ACTIONS, 0.0)
        for state, tile in STATES.items()
        if tile not in REWARDS
    }


def choose_action(q, state, rng, epsilon):
    roll = rng.random()
    choices = ACTION_NAMES if roll < epsilon else best_actions(q[state])
    return rng.choice(choices), roll


def q_update(old_value, reward, next_value, alpha, gamma):
    """Compute the target and new Q-value. A terminal move has no next value."""
    target = reward if next_value is None else reward + gamma * next_value
    return target, old_value + alpha * (target - old_value)


def train_episode(q, rng, epsilon, alpha, gamma):
    state = START
    for _ in range(STEP_LIMIT):
        action, _ = choose_action(q, state, rng, epsilon)
        next_state, reward, terminal = step(state, action)
        # The goal and trap end the task. The time limit only caps the rollout.
        best_next = None if terminal else max(q[next_state].values())
        _, new_value = q_update(q[state][action], reward, best_next, alpha, gamma)
        q[state][action] = new_value

        if terminal:
            break
        state = next_state


def rollout(q, rng):
    """Follow the greedy policy, recording the moves and rewards."""
    state = START
    moves = []
    for _ in range(STEP_LIMIT):
        action = rng.choice(best_actions(q[state]))
        state, reward, terminal = step(state, action)
        moves.append((action, reward))
        if terminal:
            return terminal, moves
    return "timeout", moves


def evaluate(q, seed, episode):
    rng = random.Random(seed)
    outcomes = Counter()
    total_reward = 0
    for _ in range(EVAL_EPISODES):
        outcome, moves = rollout(q, rng)
        outcomes[outcome] += 1
        total_reward += sum(reward for _, reward in moves)
    print(
        f"{episode:>8} {outcomes['G']:>6} {outcomes['X']:>6} "
        f"{outcomes['timeout']:>8} {total_reward / EVAL_EPISODES:>12.2f}"
    )


def print_policy(q):
    for row, line in enumerate(GRID):
        symbols = []
        for col, tile in enumerate(line):
            if tile in "#GX":
                symbols.append(tile)
            else:
                actions = best_actions(q[row, col])
                symbols.append(ARROWS[actions[0]] if len(actions) == 1 else "?")
        print(" ".join(symbols))


def play():
    controls = {"w": "up", "d": "right", "s": "down", "a": "left"}
    outcomes = {"G": "Reached the goal", "X": "Fell into the trap"}
    print("Move with w (up), d (right), s (down), a (left). Use q to quit.")
    state = START
    total_reward = 0
    moves = 0
    while True:
        for row, line in enumerate(GRID):
            symbols = ["@" if (row, col) == state else tile for col, tile in enumerate(line)]
            print(" ".join(symbols))
        try:
            key = input("Move: ").strip().lower()
        except (EOFError, KeyboardInterrupt):
            print()
            return
        if key == "q":
            return
        if key not in controls:
            print("Enter w, d, s, a, or q.")
            continue

        state, reward, terminal = step(state, controls[key])
        total_reward += reward
        moves += 1
        print(f"Reward {reward:+.2f} | Total {total_reward:+.2f} | Move {moves}/{STEP_LIMIT}")
        if terminal or moves == STEP_LIMIT:
            outcome = outcomes.get(terminal, "Time ran out")
            print(f"{outcome}. Starting a new episode.\n")
            state, total_reward, moves = START, 0, 0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--episodes", type=int, default=500, help="training episodes (default: 500)")
    parser.add_argument(
        "--epsilon", type=float, default=0.2,
        help="probability of a random training move (default: 0.2)",
    )
    parser.add_argument("--alpha", type=float, default=0.2, help="learning rate (default: 0.2)")
    parser.add_argument("--gamma", type=float, default=0.95, help="discount factor (default: 0.95)")
    parser.add_argument("--seed", type=int, default=7, help="random seed (default: 7)")
    parser.add_argument("--play", action="store_true", help="navigate the grid yourself")
    args = parser.parse_args()
    if args.episodes < 0:
        parser.error("--episodes must be nonnegative")
    for name in ("epsilon", "alpha", "gamma"):
        if not 0 <= getattr(args, name) <= 1:
            parser.error(f"--{name} must be between 0 and 1")
    if args.play:
        play()
        return

    q = new_q_table()
    rng = random.Random(args.seed)
    checkpoints = {1, args.episodes // 100, args.episodes // 25, args.episodes // 5, args.episodes}

    print(f"Greedy evaluation ({EVAL_EPISODES} attempts at each checkpoint)")
    print(f"{'Episodes':>8} {'Goals':>6} {'Traps':>6} {'Timeouts':>8} {'Mean reward':>12}")
    evaluate(q, args.seed, 0)
    for episode in range(1, args.episodes + 1):
        train_episode(q, rng, args.epsilon, args.alpha, args.gamma)
        if episode in checkpoints:
            evaluate(q, args.seed, episode)

    print("\nGreedy policy (start at bottom left, ? means a tie)")
    print_policy(q)
    print("\nQ-values at the start")
    print("  ".join(f"{action} {value:+.3f}" for action, value in q[START].items()))
    outcome, moves = rollout(q, random.Random(args.seed))
    print(f"\nExample greedy episode: {outcome}, {len(moves)} moves")
    print(" ".join(ARROWS[action] for action, _ in moves))


if __name__ == "__main__":
    main()
