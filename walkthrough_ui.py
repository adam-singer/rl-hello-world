"""Terminal controls and display shared by the learning walkthroughs."""

import argparse
import curses
import os
import random
import sys
from contextlib import suppress
from dataclasses import dataclass

from gridworld import ACTION_NAMES, GRID, STEP_LIMIT, new_q_table


PHASES = ("Choose a move", "Observe the result", "Compute the target", "Update the Q-table")
UPDATE = len(PHASES) - 1
TABLE_WIDTH = 42
MIN_WIDTH = 80
MIN_HEIGHT = 24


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
    next_value: float | None
    old_value: float
    target: float
    new_value: float
    next_action: str | None = None
    next_roll: float | None = None
    carried_action: bool = False
    target_lines: tuple[str, ...] | None = None
    target_actions: tuple[str, ...] | None = None


def describe_choice(action, roll, epsilon):
    if roll < epsilon:
        return f"Random {action} ({roll:.4g} < ε)"
    return f"Greedy {action} ({roll:.4g} ≥ ε)"


def format_square(state):
    row, column = state
    return f"({column},{row})"


def phase_details(move, args):
    choice = [describe_choice(move.action, move.roll, args.epsilon)]
    if move.carried_action:
        choice.append("Carried from the previous target")
    elif move.roll >= args.epsilon and move.target_lines is None:
        choice.append("Highest Q, with random tie breaks")

    observation = [f"{format_square(move.state)} → {format_square(move.next_state)}   r = {move.reward:+g}"]
    if move.terminal:
        outcome = "Goal reached" if move.terminal == "G" else "Trap reached"
        observation.append(f"{outcome}. Episode ends.")
    elif move.number == STEP_LIMIT:
        observation.append("Move limit. Update before reset.")

    if move.target_lines is not None:
        target = move.target_lines
    elif move.next_value is None:
        target = ("target = r at the goal or trap", f"       = {move.target:+.5g}")
    else:
        bootstrap = "max Q(next, ·)"
        next_choice = ()
        if move.next_action is not None:
            bootstrap = f"Q(next, {move.next_action})"
            selection = describe_choice(move.next_action, move.next_roll, args.epsilon)
            next_choice = (f"Next: {selection}",)
        target = (
            *next_choice,
            f"target = r + γ × {bootstrap}",
            f"       = {move.reward:+g} + {args.gamma:.4g} × ({move.next_value:+.5g})",
            f"       = {move.target:+.5g}",
        )

    gap = move.target - move.old_value
    gap_line = (f"gap = {move.target:+.5g} − ({move.old_value:+.5g}) = {gap:+.5g}",)
    update = (
        "Q ← Q + α × (target − Q)",
        *(gap_line if move.target_lines is None else ()),
        f"Q ← {move.old_value:+.5g} + {args.alpha:.4g} × ({gap:+.5g})",
        f"Q ← {move.new_value:+.5g}",
    )
    return choice, observation, target, update


def put(window, row, col, text, style=0):
    height, width = window.getmaxyx()
    if row < height and col < width - 1:
        window.addnstr(row, col, text, width - col - 1, style)


def draw_board(panel, position, accent):
    panel.box()
    put(panel, 0, 2, " Grid ", curses.A_BOLD)
    for row, line in enumerate(GRID):
        for col, tile in enumerate(line):
            occupied = (row, col) == position
            marker = "@" if occupied else " "
            style = accent | curses.A_REVERSE if occupied else 0
            put(panel, row + 1, 1 + 3 * col, f"{marker}{tile}", style)

    legend_col = 3 + 3 * max(map(len, GRID))
    put(panel, 1, legend_col, f"Agent at {format_square(position)}", curses.A_BOLD)
    put(panel, 2, legend_col, "@ agent  S start  # wall")
    put(panel, 3, legend_col, "G goal   X trap")


def values_table_height(values, available):
    ruled_height = 2 * len(values) + 3
    return ruled_height if available >= ruled_height else len(values) + 3


def draw_values_grid(panel, title, values, cell_styles, selected_square=None):
    panel.box()
    put(panel, 0, 2, f" {title} ", curses.A_BOLD)
    height, width = panel.getmaxyx()
    square_heading = "Square (x,y)" if width >= 42 else "Sq (x,y)"
    action_width, remainder = divmod(width - 6 - len(square_heading), len(ACTION_NAMES))
    columns = [(1, len(square_heading))]
    for index in range(len(ACTION_NAMES)):
        start, size = columns[-1]
        divider = start + size
        panel.vline(1, divider, curses.ACS_VLINE, height - 2)
        panel.addch(height - 1, divider, curses.ACS_BTEE)
        columns.append((divider + 1, action_width + (index < remainder)))

    ruled_rows = height >= 2 * len(values) + 3
    if ruled_rows:
        for row in range(2, height - 1, 2):
            panel.hline(row, 1, curses.ACS_HLINE, width - 2)
            panel.addch(row, 0, curses.ACS_LTEE)
            panel.addch(row, width - 1, curses.ACS_RTEE)
            for start, _ in columns[1:]:
                panel.addch(row, start - 1, curses.ACS_PLUS)

    for (start, size), text in zip(columns, (square_heading, *ACTION_NAMES)):
        put(panel, 1, start, f"{text:^{size}}", curses.A_BOLD | curses.A_UNDERLINE)

    for index, (state, entries) in enumerate(values.items()):
        row = 3 + 2 * index if ruled_rows else 2 + index
        start, size = columns[0]
        marked = state == selected_square
        label = f">{format_square(state)}" if marked else format_square(state)
        put(panel, row, start, f"{label:^{size}}", curses.A_BOLD if marked else 0)
        for (start, size), (action, value) in zip(columns[1:], entries.items()):
            label = f"{value:+.3f}"
            if len(label) > size:
                label = f"{value:+.3g}"
            put(panel, row, start, f"{label:>{size}}", cell_styles.get((state, action), 0))


def draw_marked_values(panel, title, values, marked_cells, accent):
    styles = {cell: accent | curses.A_REVERSE for cell in marked_cells}
    draw_values_grid(panel, title, values, styles)


def draw_table(panel, q, move, phase, accent):
    title = "Q-table after update" if phase == UPDATE else "Q-table before update"
    styles = {}
    if phase == 2 and move.next_value is not None:
        for action, value in q[move.next_state].items():
            if move.target_actions is not None:
                target_action = action in move.target_actions
            else:
                target_action = action == move.next_action if move.next_action else value == move.next_value
            if target_action:
                styles[move.next_state, action] = curses.A_BOLD | curses.A_UNDERLINE
    cell = move.state, move.action
    styles[cell] = styles.get(cell, 0) | accent | curses.A_REVERSE
    draw_values_grid(panel, title, q, styles, selected_square=move.state)


def draw(screen, q, move, phase, args, title):
    screen.erase()
    height, width = screen.getmaxyx()
    panel_top = 2
    board_height = max(len(GRID), 3) + 2
    table_top = panel_top + board_height - 1  # Share the grid's bottom border.
    table_height = values_table_height(q, height - table_top - 2)
    details = phase_details(move, args)
    phase_rows = [1, 4, 7, 12]
    if move.target_lines is not None:
        phase_rows = [1]
        for lines in details[:-1]:
            phase_rows.append(phase_rows[-1] + len(lines) + 1)
    algorithm_height = max(18, table_top + table_height - panel_top, phase_rows[-1] + len(details[-1]) + 2)
    controls_row = panel_top + algorithm_height + 1
    needed_height = max(MIN_HEIGHT, controls_row + 1)
    if height < needed_height or width < MIN_WIDTH:
        put(screen, 0, 0, f"Resize to {MIN_WIDTH} columns × {needed_height} rows.")
        put(screen, 1, 0, "Q quits. Use --auto to print the walkthrough.")
        screen.refresh()
        return False

    color = curses.color_pair(1) if curses.has_colors() else 0
    accent = color | curses.A_BOLD
    put(screen, 0, 0, title, accent)
    status = (
        f"Episode {move.episode}/{args.episodes}   Move {move.number}/{STEP_LIMIT}"
        f"   α {args.alpha:.4g}   γ {args.gamma:.4g}   ε {args.epsilon:.4g}"
    )
    put(screen, 1, 0, status)

    board = screen.derwin(board_height, TABLE_WIDTH, panel_top, 0)
    table = screen.derwin(table_height, TABLE_WIDTH, table_top, 0)
    algorithm = screen.derwin(algorithm_height, width - TABLE_WIDTH - 1, panel_top, TABLE_WIDTH + 1)
    position = move.state if phase == 0 else move.next_state
    draw_board(board, position, accent)
    draw_table(table, q, move, phase, accent)
    screen.addch(table_top, 0, curses.ACS_LTEE)
    screen.addch(table_top, TABLE_WIDTH - 1, curses.ACS_RTEE)
    algorithm.box()
    put(algorithm, 0, 2, " Algorithm and formula ", curses.A_BOLD)
    for index, row in enumerate(phase_rows):
        marker = ">" if index == phase else " "
        heading_style = accent | curses.A_REVERSE if index == phase else curses.A_DIM
        put(algorithm, row, 2, f"{marker} {index + 1}. {PHASES[index]}", heading_style)
        if index <= phase:
            for offset, line in enumerate(details[index], start=1):
                put(algorithm, row + offset, 2, line, accent if index == phase else 0)

    controls = "Enter / N  Continue    Q  Quit" if phase == UPDATE else (
        "Enter  Next step    N  Jump to update    Q  Quit"
    )
    put(screen, controls_row, 0, controls, curses.A_BOLD)
    screen.refresh()
    return True


def print_move(q, move, args):
    print(f"\nEpisode {move.episode} · Move {move.number}")
    for index, (heading, details) in enumerate(zip(PHASES, phase_details(move, args)), start=1):
        print(f"  {index}. {heading}")
        for line in details:
            print(f"     {line}")
    print("Q-table after update (* marks the updated cell)")
    print(f"{'Square (x,y)':>12}" + "".join(f"{name:>9}" for name in ACTION_NAMES))
    for state, values in q.items():
        cells = []
        for action, value in values.items():
            mark = "*" if (state, action) == (move.state, move.action) else " "
            cells.append(f"{value:+8.3f}{mark}")
        print(f"{format_square(state):>12}" + "".join(cells))


def show_move(screen, q, move, args, title):
    phase = UPDATE if screen is None else 0
    while True:
        if phase == UPDATE:
            q[move.state][move.action] = move.new_value
        if screen is None:
            print_move(q, move, args)
            return True

        fits = draw(screen, q, move, phase, args, title)
        key = screen.get_wch()
        if key in ("q", "Q"):
            return False
        if not fits or key not in ("\n", "\r", curses.KEY_ENTER, "n", "N"):
            continue
        if phase == UPDATE:
            return True
        phase = UPDATE if key in ("n", "N") else phase + 1


def init_screen():
    with suppress(curses.error):
        curses.curs_set(0)
    if curses.has_colors():
        background = curses.COLOR_BLACK
        with suppress(curses.error):
            curses.use_default_colors()
            background = -1
        curses.init_pair(1, curses.COLOR_CYAN, background)


def walkthrough(screen, args, title, episode_moves):
    if screen is not None:
        init_screen()

    q = new_q_table()
    rng = random.Random(args.seed)
    for episode in range(1, args.episodes + 1):
        for move in episode_moves(q, rng, args, episode):
            # Present and apply this update before the algorithm continues.
            if not show_move(screen, q, move, args, title):
                return False
    return True


def run(title, description, episode_moves, *, default_seed=7):
    parser = argparse.ArgumentParser(
        description=description, formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--episodes", type=int, default=1, help="number of episodes to walk through")
    parser.add_argument("--epsilon", type=float, default=0.2, help="probability of a random move")
    parser.add_argument("--alpha", type=float, default=0.2, help="learning rate")
    parser.add_argument("--gamma", type=float, default=0.95, help="discount factor")
    parser.add_argument("--seed", type=int, default=default_seed, help="random seed")
    parser.add_argument("--auto", action="store_true", help="print every move and table without pausing")
    args = parser.parse_args()
    if args.episodes < 1:
        parser.error("--episodes must be at least 1")
    for name in ("epsilon", "alpha", "gamma"):
        if not 0 <= getattr(args, name) <= 1:
            parser.error(f"--{name} must be between 0 and 1")

    run_terminal(walkthrough, args, title, episode_moves)


def run_terminal(display, args, *display_args):
    terminal = sys.stdin.isatty() and sys.stdout.isatty() and os.environ.get("TERM", "dumb") != "dumb"
    try:
        if terminal and not args.auto:
            if curses.wrapper(display, args, *display_args):
                print("Walkthrough complete.")
        else:
            display(None, args, *display_args)
    except KeyboardInterrupt:
        print("\nWalkthrough stopped.")
    except BrokenPipeError:
        # A pager or head can close the output before the walkthrough ends.
        with open(os.devnull, "w") as sink:
            os.dup2(sink.fileno(), sys.stdout.fileno())
