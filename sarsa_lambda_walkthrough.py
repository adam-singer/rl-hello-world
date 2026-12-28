"""Watch accumulating eligibility traces in tabular SARSA(λ)."""

import argparse
import curses
import random
from copy import deepcopy
from dataclasses import dataclass

from gridworld import (
    ARROWS, GRID, START, STEP_LIMIT, Transition, choose_action, goal_route, new_q_table, q_update, step,
)
from walkthrough_ui import (
    MIN_WIDTH, draw_board, draw_marked_values, format_square, init_screen, put, run_terminal,
    values_table_height,
)


LAMBDA_PRESETS = (0.0, 0.5, 0.9)
LEFT_WIDTH = 40


@dataclass(frozen=True)
class TraceFrame:
    q: dict
    traces: dict
    updates: dict
    target: float | None = None
    error: float | None = None
    roll: float | None = None


@dataclass(frozen=True)
class TraceEpisode:
    route: tuple[Transition, ...]
    frames: list[TraceFrame]


def update_traces(q, traces, move, next_value, alpha, gamma, decay, roll=None):
    old_value = q[move.state][move.action]
    target, _ = q_update(old_value, move.reward, next_value, alpha, gamma)
    error = target - old_value

    # Decay each old trace, then add one visit to the move just taken.
    updates = {}
    for state, row in traces.items():
        for action, trace in row.items():
            trace *= decay
            if (state, action) == (move.state, move.action):
                trace += 1
            row[action] = trace
            if trace:
                before = q[state][action]
                after = before + alpha * error * trace
                q[state][action] = after
                updates[state, action] = (before, after)
    return TraceFrame(deepcopy(q), deepcopy(traces), updates, target, error, roll)


def accumulating_updates(q, traces, alpha, gamma, decay):
    def update(move, next_value, roll=None):
        return update_traces(q, traces, move, next_value, alpha, gamma, decay, roll)

    return update


def trace_frames(route, alpha, gamma, lambda_value, make_update=accumulating_updates):
    q = new_q_table()
    traces = new_q_table()
    update = make_update(q, traces, alpha, gamma, gamma * lambda_value)
    frames = [TraceFrame(deepcopy(q), deepcopy(traces), {})]
    for index, move in enumerate(route):
        next_value = None
        if not move.terminal:
            next_move = route[index + 1]
            next_value = q[next_move.state][next_move.action]
        frames.append(update(move, next_value))
    return frames


def train_episodes(args, lambda_value, make_update=accumulating_updates):
    q = new_q_table()
    rng = random.Random(args.seed)
    decay = args.gamma * lambda_value
    for _ in range(args.episodes):
        traces = new_q_table()
        update = make_update(q, traces, args.alpha, args.gamma, decay)
        frames = [TraceFrame(deepcopy(q), deepcopy(traces), {})]
        route = []
        state = START
        action, roll = choose_action(q, state, rng, args.epsilon)
        for _ in range(STEP_LIMIT):
            next_state, reward, terminal = step(state, action)
            move = Transition(state, action, reward, next_state, terminal)
            route.append(move)
            next_value = None
            if not terminal:
                next_action, next_roll = choose_action(q, next_state, rng, args.epsilon)
                next_value = q[next_state][next_action]
            frames.append(update(move, next_value, roll))
            if terminal:
                break
            # Keep the action used in the target for the next turn.
            state, action, roll = next_state, next_action, next_roll
        yield TraceEpisode(tuple(route), frames)


def episode_outcome(episode):
    return {"G": "Goal reached", "X": "Trap reached"}.get(episode.route[-1].terminal, "Move limit")


def draw_trace_tables(screen, episode, index, headings, formula_title, formulas, controls):
    screen.erase()
    frame = episode.frames[index]
    height, width = screen.getmaxyx()
    board_height = max(len(GRID), 4) + 2
    table_top = 2 + board_height
    table_height = values_table_height(frame.q, height - table_top - 1)
    controls_row = table_top + table_height
    if width < MIN_WIDTH or height <= controls_row:
        put(screen, 0, 0, f"Resize to {MIN_WIDTH} columns × {controls_row + 1} rows.")
        put(screen, 1, 0, "Q quits. Use --auto to print the walkthrough.")
        screen.refresh()
        return False

    accent = curses.A_BOLD | (curses.color_pair(1) if curses.has_colors() else 0)
    move = episode.route[index - 1] if index else None
    position = move.next_state if move else START
    for row, heading in enumerate(headings):
        put(screen, row, 0, heading, accent if row == 0 else 0)

    right_col = LEFT_WIDTH + 1
    right_width = width - right_col
    draw_board(screen.derwin(board_height, LEFT_WIDTH, 2, 0), position, accent)
    formula = screen.derwin(board_height, right_width, 2, right_col)
    formula.box()
    put(formula, 0, 2, f" {formula_title} ", curses.A_BOLD)
    for row, line in enumerate(formulas, start=1):
        put(formula, row, 2, line, accent if row == 2 else 0)

    changed = {cell for cell, (before, after) in frame.updates.items() if before != after}
    current = {(move.state, move.action)} if move else set()
    q_panel = screen.derwin(table_height, LEFT_WIDTH, table_top, 0)
    trace_panel = screen.derwin(table_height, right_width, table_top, right_col)
    draw_marked_values(q_panel, f"Q-table · {len(changed)} changed", frame.q, changed, accent)
    draw_marked_values(trace_panel, "Traces · current move highlighted", frame.traces, current, accent)
    put(screen, controls_row, 0, controls, curses.A_BOLD)
    screen.refresh()
    return True


def trace_headings(args, episode, index, lambda_value, episode_number, title):
    frame = episode.frames[index]
    move = episode.route[index - 1] if index else None
    caption = "Start · traces reset" if args.train else "Start"
    if move:
        result = episode_outcome(episode) if index == len(episode.route) else f"Moved {move.action}"
        caption = f"{result}  r {move.reward:+g}"
    move_limit = len(episode.route)
    if args.train:
        move_limit = STEP_LIMIT
        title = f"{title}   Episode {episode_number}/{args.episodes}   ε {args.epsilon:g}"
        if move:
            mode = "Explore" if frame.roll < args.epsilon else "Greedy"
            title += f"   {mode} {move.action}"
    status = f"Move {index}/{move_limit}   {caption}   α {args.alpha:g}   γ {args.gamma:g}   λ {lambda_value:g}"
    return title, status


def draw(screen, args, episode, index, lambda_value, episode_number, first_goal):
    frame = episode.frames[index]
    move = episode.route[index - 1] if index else None
    error_formula = "δ = r − Q(now)" if move and move.terminal else "δ = r + γQ(next) − Q(now)"
    error_label = f"   δ {frame.error:+.4g}" if index else ""
    formulas = (
        error_formula, f"Decay γλ = {args.gamma * lambda_value:.5g}",
        "e ← γλ × e, then +1 for this move", f"Q ← Q + α × δ × e{error_label}",
    )

    controls = "Enter/→ Next  ← Back  Q Quit"
    if args.train:
        controls += "  E/P Episode"
        controls += "  G First goal" if first_goal is not None else "  No goal this run"
    else:
        controls += "  G Goal"
        if args.lambda_value is None:
            controls += "  1 λ=0  2 λ=0.5  3 λ=0.9"
    title = "SARSA(λ) training" if args.train else "SARSA(λ) walkthrough"
    headings = trace_headings(args, episode, index, lambda_value, episode_number, title)
    return draw_trace_tables(screen, episode, index, headings, "Update and decay", formulas, controls)


def print_trace(episode, epsilon, describe_update=None):
    for index, move in enumerate(episode.route, start=1):
        frame = episode.frames[index]
        outcome = f" · {episode_outcome(episode)}" if index == len(episode.route) else ""
        choice = ""
        if frame.roll is not None:
            mode = "Explore" if frame.roll < epsilon else "Greedy"
            choice = f" · {mode} (roll {frame.roll:.4g})"
        print(f"  Move {index} · {format_square(move.state)} {move.action} · r {move.reward:+g} · "
              f"target {frame.target:+.5g} · δ {frame.error:+.5g}{choice}{outcome}")
        if describe_update is not None:
            print(f"    {describe_update(frame)}")
        for (state, action), (before, after) in frame.updates.items():
            trace = frame.traces[state][action]
            print(f"    {format_square(state)} {action:<5} e {trace:.5g}   Q {before:+.5g} → {after:+.5g}")


def display(screen, args, route):
    if args.train:
        value = LAMBDA_PRESETS[1] if args.lambda_value is None else args.lambda_value
        values = (value,)
        experiments = [list(train_episodes(args, value))]
    else:
        values = LAMBDA_PRESETS if args.lambda_value is None else (args.lambda_value,)
        experiments = [[TraceEpisode(route, trace_frames(route, args.alpha, args.gamma, value))]
                       for value in values]
    if screen is None:
        if args.train:
            print(f"SARSA(λ) training   ε = {args.epsilon:g}   seed = {args.seed}")
        else:
            print("Shared route  " + " ".join(ARROWS[move.action] for move in route))
        for value, episodes in zip(values, experiments):
            print(f"\nλ = {value:g}   Decay γλ = {args.gamma * value:.5g}")
            for number, episode in enumerate(episodes, start=1):
                if args.train:
                    print(f"\nEpisode {number}/{len(episodes)} · {episode_outcome(episode)}")
                print_trace(episode, args.epsilon)
            if args.train:
                outcomes = [episode_outcome(episode) for episode in episodes]
                print(f"\nGoals {outcomes.count('Goal reached')}/{len(outcomes)}   "
                      f"Traps {outcomes.count('Trap reached')}   Move limits {outcomes.count('Move limit')}")
        return

    def draw_episode(screen, episode, index, selected, episode_number, first_goal):
        return draw(screen, args, episode, index, values[selected], episode_number, first_goal)

    browse_episodes(screen, experiments, 1 if len(values) > 1 else 0, draw_episode)


def browse_episodes(screen, experiments, selected, draw_episode):
    init_screen()
    episode_index = 0
    index = 0
    first_goal = next((i for i, episode in enumerate(experiments[selected])
                       if episode.route[-1].terminal == "G"), None)
    while True:
        episodes = experiments[selected]
        episode = episodes[episode_index]
        fits = draw_episode(screen, episode, index, selected, episode_index + 1, first_goal)
        key = screen.get_wch()
        if key in ("q", "Q"):
            return
        if not fits:
            continue
        if key in ("\n", "\r", curses.KEY_ENTER, curses.KEY_RIGHT):
            if index == len(episode.route) and episode_index + 1 < len(episodes):
                episode_index += 1
                index = 0
            else:
                index = min(index + 1, len(episode.route))
        elif key == curses.KEY_LEFT:
            if index == 0 and episode_index > 0:
                episode_index -= 1
                index = len(episodes[episode_index].route)
            else:
                index = max(index - 1, 0)
        elif key in ("g", "G") and first_goal is not None:
            episode_index, index = first_goal, len(episodes[first_goal].route)
        elif key in ("e", "E") and episode_index + 1 < len(episodes):
            episode_index, index = episode_index + 1, 0
        elif key in ("p", "P") and episode_index > 0:
            episode_index, index = episode_index - 1, 0
        elif len(experiments) > 1 and key in ("1", "2", "3")[:len(experiments)]:
            selected = int(key) - 1


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--lambda", dest="lambda_value", type=float, help="use one custom trace parameter")
    parser.add_argument("--alpha", type=float, default=0.2, help="learning rate")
    parser.add_argument("--gamma", type=float, default=0.95, help="discount factor")
    parser.add_argument("--train", action="store_true", help="learn routes from experience instead of replaying a route")
    parser.add_argument("--episodes", type=int, default=12, help="number of training episodes with --train")
    parser.add_argument("--epsilon", type=float, default=0.2, help="probability of a random move with --train")
    parser.add_argument("--seed", type=int, default=7, help="random seed with --train")
    parser.add_argument("--auto", action="store_true", help="print each move's traces and updates without pausing")
    args = parser.parse_args()
    if args.episodes < 1:
        parser.error("--episodes must be at least 1")
    for name, value in (("alpha", args.alpha), ("gamma", args.gamma),
                        ("lambda", args.lambda_value), ("epsilon", args.epsilon)):
        if value is not None and not 0 <= value <= 1:
            parser.error(f"--{name} must be between 0 and 1")
    route = () if args.train else goal_route()
    if not args.train and not route:
        parser.error(f"No safe route from the start to the goal within {STEP_LIMIT} moves.")
    run_terminal(display, args, route)


if __name__ == "__main__":
    main()
