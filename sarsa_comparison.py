"""Compare 1-step and 3-step SARSA on a shared route to the goal."""

import argparse
import curses
from copy import deepcopy
from dataclasses import dataclass

from gridworld import ARROWS, GRID, START, STEP_LIMIT, goal_route, new_q_table, q_update
from walkthrough_ui import (
    MIN_WIDTH, draw_board, draw_marked_values, format_square, init_screen, put, run_terminal,
    values_table_height,
)


HORIZONS = (1, 3)
LEFT_WIDTH = 40
ALGORITHM_HEIGHT = 14
ALGORITHM_LINES = {
    1: (
        "1. Observe one reward.",
        "2. Read Q for the next route move.",
        "3. Update the move just taken.",
        "T = r₁ + γ × Q(s₁, a₁)",
    ),
    3: (
        "1. Collect three rewards.",
        "2. Read Q for the route move at s₃.",
        "3. Update the oldest pending move.",
        "T = r₁ + γr₂ + γ²r₃ + γ³Q(s₃,a₃)",
    ),
}


@dataclass(frozen=True)
class Update:
    state: tuple[int, int]
    action: str
    target: float
    before: float
    after: float


@dataclass(frozen=True)
class Frame:
    tables: dict
    updates: dict[int, list[Update]]


def apply_updates(q, route, observed, horizon, alpha, gamma):
    """Apply the updates whose reward windows complete on this move."""
    terminal = route[observed - 1].terminal
    if observed < horizon and not terminal:
        return []

    oldest = max(0, observed - horizon)
    # A terminal transition makes every remaining reward window available.
    stop = observed if terminal else oldest + 1
    updates = []
    for index in range(oldest, stop):
        transition = route[index]
        rewards = route[index:observed]
        discounted_return = sum(gamma**i * move.reward for i, move in enumerate(rewards))
        next_value = None
        if not terminal:
            next_move = route[observed]
            next_value = q[next_move.state][next_move.action]
        before = q[transition.state][transition.action]
        target, after = q_update(before, discounted_return, next_value, alpha, gamma**len(rewards))
        q[transition.state][transition.action] = after
        updates.append(Update(transition.state, transition.action, target, before, after))
    return updates


def comparison_frames(route, alpha, gamma):
    tables = {horizon: new_q_table() for horizon in HORIZONS}
    frames = [Frame(deepcopy(tables), {horizon: [] for horizon in HORIZONS})]
    for observed in range(1, len(route) + 1):
        updates = {
            horizon: apply_updates(table, route, observed, horizon, alpha, gamma)
            for horizon, table in tables.items()
        }
        frames.append(Frame(deepcopy(tables), updates))
    return frames


def draw_table(panel, horizon, q, updates, accent):
    changed = {(update.state, update.action) for update in updates if update.before != update.after}
    draw_marked_values(panel, f"{horizon}-step SARSA · {len(changed)} changed", q, changed, accent)


def target_lines(frame):
    if not any(frame.updates.values()):
        return ["Both tables start at zero."]
    lines = []
    for horizon, updates in frame.updates.items():
        if not updates:
            lines.append(f"{horizon}-step  Collecting rewards…")
        for index, update in enumerate(updates):
            label = f"{horizon}-step" if index == 0 else "      "
            where = f"{format_square(update.state)} {ARROWS[update.action]}"
            lines.append(f"{label}  {where:<9}  {update.target:+.5g}")
    return lines


def draw_algorithm(panel, horizon, updates, index, terminal, accent):
    panel.box()
    put(panel, 0, 2, f" {horizon}-step algorithm and formula ", curses.A_BOLD)
    for row, line in enumerate(ALGORITHM_LINES[horizon], start=1):
        style = curses.A_BOLD if row == len(ALGORITHM_LINES[horizon]) else 0
        put(panel, row, 2, line, style)
    put(panel, 5, 2, "Q ← Q + α × (T − Q)", curses.A_BOLD)

    if terminal:
        status = "Use the final reward as the target." if horizon == 1 else (
            "Use rewards for all pending moves."
        )
    elif updates:
        status = "Update from this move"
    elif index:
        status = f"Waiting for rewards ({index}/{horizon})."
    else:
        status = "Both tables start at zero."
    put(panel, 6, 2, status, accent)

    for row, update in enumerate(updates):
        square = format_square(update.state)
        put(panel, 7 + 2 * row, 2, f"{square} {ARROWS[update.action]}  T = {update.target:+.5g}", accent)
        put(panel, 8 + 2 * row, 2, f"  Q: {update.before:+.5g} → {update.after:+.5g}", accent)


def draw(screen, args, route, frame, index, formula_view):
    screen.erase()
    height, width = screen.getmaxyx()
    board_height = max(len(GRID), 4) + 2
    table_top = 2 + board_height
    compact_height = len(frame.tables[1]) + 3
    available = height - table_top - 1
    if width < MIN_WIDTH or available < compact_height:
        put(screen, 0, 0, f"Resize to {MIN_WIDTH} columns × {table_top + compact_height + 1} rows.")
        put(screen, 1, 0, "Q quits. Use --auto to print the comparison.")
        screen.refresh()
        return False

    show_both = available >= compact_height + ALGORITHM_HEIGHT
    show_formulas = show_both or (formula_view and available >= ALGORITHM_HEIGHT)
    show_tables = show_both or not show_formulas
    table_space = available - (ALGORITHM_HEIGHT if show_formulas else 0)
    table_height = values_table_height(frame.tables[1], table_space)

    accent = curses.A_BOLD | (curses.color_pair(1) if curses.has_colors() else 0)
    position, caption = START, "Start"
    terminal = False
    if index:
        move = route[index - 1]
        position = move.next_state
        terminal = move.terminal == "G"
        caption = "Goal reached" if terminal else f"Moved {move.action}"
        caption += f"  r {move.reward:+g}"

    put(screen, 0, 0, "1-step and 3-step SARSA", accent)
    put(screen, 1, 0, f"Move {index}/{len(route)}   {caption}   α {args.alpha:g}   γ {args.gamma:g}")
    right_col = LEFT_WIDTH + 1
    right_width = width - right_col
    draw_board(screen.derwin(board_height, LEFT_WIDTH, 2, 0), position, accent)
    targets = screen.derwin(board_height, right_width, 2, right_col)
    targets.box()
    put(targets, 0, 2, " Return targets ", curses.A_BOLD)
    for row, line in enumerate(target_lines(frame), start=1):
        put(targets, row, 2, line)

    algorithm_top = table_top + (table_height if show_tables else 0)
    for horizon, (col, panel_width) in zip(HORIZONS, ((0, LEFT_WIDTH), (right_col, right_width))):
        if show_tables:
            table = screen.derwin(table_height, panel_width, table_top, col)
            draw_table(table, horizon, frame.tables[horizon], frame.updates[horizon], accent)
        if show_formulas:
            algorithm = screen.derwin(ALGORITHM_HEIGHT, panel_width, algorithm_top, col)
            draw_algorithm(algorithm, horizon, frame.updates[horizon], index, terminal, accent)

    controls = "Enter/→ Next   ← Back   G Goal   Q Quit"
    if not show_both and available >= ALGORITHM_HEIGHT:
        controls += "   F Tables" if show_formulas else "   F Formulas"
    bottom = algorithm_top + (ALGORITHM_HEIGHT if show_formulas else 0)
    put(screen, max(bottom, table_top + compact_height), 0, controls, curses.A_BOLD)
    screen.refresh()
    return True


def print_comparison(route, frames):
    print("Shared route  " + " ".join(ARROWS[move.action] for move in route))
    for index, move in enumerate(route, start=1):
        outcome = " · Goal reached" if move.terminal else ""
        print(f"\nMove {index} · {format_square(move.state)} {move.action} → "
              f"{format_square(move.next_state)} · r = {move.reward:+g}{outcome}")
        for horizon, updates in frames[index].updates.items():
            print(f"  {horizon}-step SARSA")
            if not updates:
                print("    Collecting rewards…")
            for update in updates:
                marker = "*" if update.before != update.after else " "
                print(f"   {marker} Q{format_square(update.state)} {update.action}: "
                      f"{update.before:+.5g} → {update.after:+.5g}  (target {update.target:+.5g})")


def display(screen, args, route):
    frames = comparison_frames(route, args.alpha, args.gamma)
    if screen is None:
        print_comparison(route, frames)
        return

    init_screen()
    index = 0
    formula_view = False
    while True:
        fits = draw(screen, args, route, frames[index], index, formula_view)
        key = screen.get_wch()
        if key in ("q", "Q"):
            return
        if not fits:
            continue
        if key in ("\n", "\r", curses.KEY_ENTER, curses.KEY_RIGHT):
            index = min(index + 1, len(route))
        elif key == curses.KEY_LEFT:
            index = max(index - 1, 0)
        elif key in ("g", "G"):
            index = len(route)
        elif key in ("f", "F"):
            formula_view = not formula_view


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--alpha", type=float, default=0.2, help="learning rate")
    parser.add_argument("--gamma", type=float, default=0.95, help="discount factor")
    parser.add_argument("--auto", action="store_true", help="print every move's updates without pausing")
    args = parser.parse_args()
    for name in ("alpha", "gamma"):
        if not 0 <= getattr(args, name) <= 1:
            parser.error(f"--{name} must be between 0 and 1")
    route = goal_route()
    if not route:
        parser.error(f"No safe route from the start to the goal within {STEP_LIMIT} moves.")
    run_terminal(display, args, route)


if __name__ == "__main__":
    main()
