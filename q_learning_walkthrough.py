"""Step through Q-learning in the terminal, one move at a time."""

import argparse
import curses
import os
import random
import sys
from contextlib import suppress
from dataclasses import dataclass

from gridworld import (
    ACTION_NAMES, START, STEP_LIMIT, choose_action, new_q_table, q_update, step,
)


PHASES = ("Choose a move", "Observe the result", "Compute the target", "Update the Q-table")
UPDATE = len(PHASES) - 1
TABLE_WIDTH = 42
MIN_WIDTH = 80
MIN_HEIGHT = 24
CELL_WIDTH = 8


@dataclass(frozen=True)
class Move:
    episode: int
    number: int
    state: tuple[int, int]
    action: str
    roll: float
    next_state: tuple[int, int]
    reward: float
    terminal: str | None
    best_next: float | None
    old_value: float
    target: float
    new_value: float


def phase_details(move, args):
    if move.roll < args.epsilon:
        choice = (f"Random {move.action} (roll {move.roll:.4g} < ε)",)
    else:
        choice = (
            f"Greedy {move.action} (roll {move.roll:.4g} ≥ ε)",
            "Highest Q, with random tie breaks",
        )

    observation = [f"{move.state} → {move.next_state}   r = {move.reward:+g}"]
    if move.terminal:
        outcome = "Goal reached" if move.terminal == "G" else "Trap reached"
        observation.append(f"{outcome}. Episode ends.")
    elif move.number == STEP_LIMIT:
        observation.append("Move limit. Update before reset.")

    if move.best_next is None:
        target = ("target = r at the goal or trap", f"       = {move.target:+.5g}")
    else:
        target = (
            "target = r + γ × max Q(next, ·)",
            f"       = {move.reward:+g} + {args.gamma:.4g} × ({move.best_next:+.5g})",
            f"       = {move.target:+.5g}",
        )

    gap = move.target - move.old_value
    update = (
        "Q ← Q + α × (target − Q)",
        f"gap = {move.target:+.5g} − ({move.old_value:+.5g}) = {gap:+.5g}",
        f"Q ← {move.old_value:+.5g} + {args.alpha:.4g} × ({gap:+.5g})",
        f"Q ← {move.new_value:+.5g}",
    )
    return choice, observation, target, update


def put(window, row, col, text, style=0):
    height, width = window.getmaxyx()
    if row < height and col < width - 1:
        window.addnstr(row, col, text, width - col - 1, style)


def draw_table(panel, q, move, phase, accent):
    title = " Q-table after update " if phase == UPDATE else " Q-table before update "
    put(panel, 0, 2, title, curses.A_BOLD)
    header = f"{'Square':>{CELL_WIDTH}}" + "".join(f"{action:>{CELL_WIDTH}}" for action in ACTION_NAMES)
    put(panel, 2, 1, header, curses.A_BOLD)

    for row, (state, values) in enumerate(q.items(), start=4):
        selected = state == move.state
        marker = ">" if selected else " "
        label = f"{marker}{state[0]},{state[1]}"
        put(panel, row, 1, f"{label:>{CELL_WIDTH}}", accent if selected else 0)
        for index, (action, value) in enumerate(values.items(), start=1):
            style = 0
            if selected and action == move.action:
                style = accent | curses.A_REVERSE
            elif phase == 2 and state == move.next_state and value == move.best_next:
                style = curses.A_BOLD | curses.A_UNDERLINE
            put(panel, row, 1 + index * CELL_WIDTH, f"{value:+{CELL_WIDTH}.3f}", style)


def draw(screen, q, move, phase, args):
    screen.erase()
    height, width = screen.getmaxyx()
    panel_height = max(MIN_HEIGHT - 6, len(q) + 5)
    needed_height = panel_height + 6
    if height < needed_height or width < MIN_WIDTH:
        put(screen, 0, 0, f"Resize to {MIN_WIDTH} columns × {needed_height} rows.")
        put(screen, 1, 0, "Q quits. Use --auto to print the walkthrough.")
        screen.refresh()
        return False

    color = curses.color_pair(1) if curses.has_colors() else 0
    accent = color | curses.A_BOLD
    put(screen, 0, 0, "Q-learning walkthrough", accent)
    status = (
        f"Episode {move.episode}/{args.episodes}   Move {move.number}/{STEP_LIMIT}"
        f"   α {args.alpha:.4g}   γ {args.gamma:.4g}   ε {args.epsilon:.4g}"
    )
    put(screen, 1, 0, status)

    table = screen.derwin(panel_height, TABLE_WIDTH, 3, 0)
    algorithm = screen.derwin(panel_height, width - TABLE_WIDTH - 1, 3, TABLE_WIDTH + 1)
    table.box()
    algorithm.box()
    draw_table(table, q, move, phase, accent)
    put(algorithm, 0, 2, " Algorithm and formula ", curses.A_BOLD)
    details = phase_details(move, args)
    for index, row in enumerate((1, 4, 7, 12)):
        marker = ">" if index == phase else " "
        heading_style = accent | curses.A_REVERSE if index == phase else curses.A_DIM
        put(algorithm, row, 2, f"{marker} {index + 1}. {PHASES[index]}", heading_style)
        if index <= phase:
            for offset, line in enumerate(details[index], start=1):
                put(algorithm, row + offset, 2, line, accent if index == phase else 0)

    controls = "Enter / N  Continue    Q  Quit" if phase == UPDATE else (
        "Enter  Next step    N  Jump to update    Q  Quit"
    )
    put(screen, panel_height + 4, 0, controls, curses.A_BOLD)
    screen.refresh()
    return True


def print_move(q, move, args):
    print(f"\nEpisode {move.episode} · Move {move.number}")
    for index, (heading, details) in enumerate(zip(PHASES, phase_details(move, args)), start=1):
        print(f"  {index}. {heading}")
        for line in details:
            print(f"     {line}")
    print("Q-table after update (* marks the updated cell)")
    print(f"{'Square':>9}" + "".join(f"{name:>9}" for name in ACTION_NAMES))
    for state, values in q.items():
        cells = []
        for action, value in values.items():
            mark = "*" if (state, action) == (move.state, move.action) else " "
            cells.append(f"{value:+8.3f}{mark}")
        print(f"{str(state):>9}" + "".join(cells))


def show_move(screen, q, move, args):
    phase = UPDATE if screen is None else 0
    while True:
        if phase == UPDATE:
            q[move.state][move.action] = move.new_value
        if screen is None:
            print_move(q, move, args)
            return True

        fits = draw(screen, q, move, phase, args)
        key = screen.get_wch()
        if key in ("q", "Q"):
            return False
        if not fits or key not in ("\n", "\r", curses.KEY_ENTER, "n", "N"):
            continue
        if phase == UPDATE:
            return True
        phase = UPDATE if key in ("n", "N") else phase + 1


def walkthrough(screen, args):
    if screen is not None:
        with suppress(curses.error):
            curses.curs_set(0)
        if curses.has_colors():
            background = curses.COLOR_BLACK
            with suppress(curses.error):
                curses.use_default_colors()
                background = -1
            curses.init_pair(1, curses.COLOR_CYAN, background)

    q = new_q_table()
    rng = random.Random(args.seed)
    for episode in range(1, args.episodes + 1):
        state = START
        for number in range(1, STEP_LIMIT + 1):
            action, roll = choose_action(q, state, rng, args.epsilon)
            next_state, reward, terminal = step(state, action)
            best_next = None if terminal else max(q[next_state].values())
            old_value = q[state][action]
            target, new_value = q_update(old_value, reward, best_next, args.alpha, args.gamma)
            move = Move(
                episode, number, state, action, roll, next_state, reward, terminal,
                best_next, old_value, target, new_value,
            )
            if not show_move(screen, q, move, args):
                return False
            if terminal:
                break
            state = next_state
    return True


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--episodes", type=int, default=1, help="number of episodes to walk through")
    parser.add_argument("--epsilon", type=float, default=0.2, help="probability of a random move")
    parser.add_argument("--alpha", type=float, default=0.2, help="learning rate")
    parser.add_argument("--gamma", type=float, default=0.95, help="discount factor")
    parser.add_argument("--seed", type=int, default=7, help="random seed")
    parser.add_argument("--auto", action="store_true", help="print every move and table without pausing")
    args = parser.parse_args()
    if args.episodes < 1:
        parser.error("--episodes must be at least 1")
    for name in ("epsilon", "alpha", "gamma"):
        if not 0 <= getattr(args, name) <= 1:
            parser.error(f"--{name} must be between 0 and 1")

    terminal = sys.stdin.isatty() and sys.stdout.isatty() and os.environ.get("TERM", "dumb") != "dumb"
    try:
        if terminal and not args.auto:
            if curses.wrapper(walkthrough, args):
                print("Walkthrough complete.")
        else:
            walkthrough(None, args)
    except KeyboardInterrupt:
        print("\nWalkthrough stopped.")
    except BrokenPipeError:
        # A pager or head can close the output before the walkthrough ends.
        with open(os.devnull, "w") as sink:
            os.dup2(sink.fileno(), sys.stdout.fileno())


if __name__ == "__main__":
    main()
