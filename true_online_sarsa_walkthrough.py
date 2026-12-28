"""Compare tabular True Online SARSA(λ) with accumulating-trace SARSA(λ)."""

import argparse
from copy import deepcopy
from dataclasses import dataclass

from gridworld import ACTION_NAMES, ARROWS, START, STEP_LIMIT, Transition, goal_route, step
from sarsa_lambda_walkthrough import (
    TraceEpisode, TraceFrame, browse_episodes, draw_trace_tables, episode_outcome, print_trace,
    trace_frames, trace_headings, train_episodes,
)
from walkthrough_ui import format_square, run_terminal


@dataclass(frozen=True)
class DutchTraceFrame(TraceFrame):
    previous_prediction: float = 0.0
    next_prediction: float = 0.0
    correction: float = 0.0
    old_trace: float = 0.0
    trace_increment: float = 0.0


def true_online_updates(q, traces, alpha, gamma, decay):
    """Return one episode's updater, initially with Q_old = 0."""
    previous_prediction = 0.0

    def update(move, next_value, roll=None):
        nonlocal previous_prediction
        current = move.state, move.action
        prediction = q[move.state][move.action]
        next_prediction = 0.0 if next_value is None else next_value
        target = move.reward + gamma * next_prediction
        error = target - prediction
        correction = prediction - previous_prediction
        old_trace = traces[move.state][move.action]
        increment = 1 - alpha * decay * old_trace

        changes = {}
        for state, row in traces.items():
            for action, old_entry in row.items():
                active = (state, action) == current
                trace = decay * old_entry + (increment if active else 0)
                row[action] = trace
                if trace or active:
                    before = q[state][action]
                    # The one-hot feature equals one at the current cell only.
                    delta = alpha * (error * trace + correction * (trace - int(active)))
                    after = before + delta
                    q[state][action] = after
                    changes[state, action] = (before, after)

        frame = DutchTraceFrame(
            deepcopy(q), deepcopy(traces), changes, target, error, roll,
            previous_prediction, next_prediction, correction, old_trace, increment,
        )
        # Keep the next prediction as it was before this update changed Q.
        previous_prediction = next_prediction
        return frame

    return update


def comparison_route():
    route = goal_route()
    if route and len(route) + 2 <= STEP_LIMIT:
        for action in reversed(ACTION_NAMES):
            next_state, reward, terminal = step(START, action)
            if next_state == START and not terminal:
                bump = Transition(START, action, reward, next_state, terminal)
                return (bump, bump, *route)
    return route


def draw(screen, args, episode, index, selected, episode_number, first_goal):
    frame = episode.frames[index]
    decay = args.gamma * args.lambda_value
    if args.train or selected == 1:
        title = "True Online SARSA(λ) training" if args.train else "True Online SARSA(λ) · shared route"
        if index:
            move = episode.route[index - 1]
            trace = frame.traces[move.state][move.action]
            formulas = (
                f"δ {frame.error:+.5g}   c=Q−Qold {frame.correction:+.5g}",
                f"e(now) {frame.old_trace:.5g} → {trace:.5g}   add {frame.trace_increment:.5g}",
                f"Qold {frame.previous_prediction:+.5g}   Q(next) {frame.next_prediction:+.5g}",
                "ΔQ = α[δe + c(e − active)]",
            )
        else:
            formulas = (
                "Start with e=0 and Qold=0",
                f"Dutch trace decay γλ = {decay:.5g}",
                "Add 1 − α γλ e(old) to active",
                "ΔQ = α[δe + c(e − active)]",
            )
        panel_title = "Dutch trace and correction"
    else:
        title = "Accumulating SARSA(λ) · shared route"
        error = f"δ {frame.error:+.5g}" if index else "Start with e=0"
        formulas = (error, f"Decay γλ = {decay:.5g}", "e ← γλ × e, then +1 for this move", "ΔQ = α × δ × e")
        panel_title = "Accumulating trace"

    headings = trace_headings(args, episode, index, args.lambda_value, episode_number, title)
    controls = "Enter/→ Next  ← Back  Q Quit"
    if args.train:
        controls += "  E/P Episode"
        controls += "  G First goal" if first_goal is not None else "  No goal this run"
    else:
        controls += "  G Goal  1 Accumulating  2 True online"
    return draw_trace_tables(screen, episode, index, headings, panel_title, formulas, controls)


def describe_update(frame):
    return (f"Qold {frame.previous_prediction:+.6g}   Q(next) {frame.next_prediction:+.6g}   "
            f"correction {frame.correction:+.6g}   Dutch increment {frame.trace_increment:.6g}")


def print_comparison(ordinary, true_online):
    route = true_online.route
    state, action = route[0].state, route[0].action
    print("Shared route  " + " ".join(ARROWS[move.action] for move in route))
    print(f"Watching {format_square(state)} {action} in both tables")
    for number, move in enumerate(route, start=1):
        print(f"\nMove {number} · {format_square(move.state)} {move.action} · r {move.reward:+g}")
        for label, episode in (("Accumulating", ordinary), ("True online", true_online)):
            frame = episode.frames[number]
            print(f"  {label:<12} e {frame.traces[state][action]:.8g}  "
                  f"Q {frame.q[state][action]:+.8g}  δ {frame.error:+.6g}")
        print(f"  {describe_update(true_online.frames[number])}")


def display(screen, args, route):
    if args.train:
        experiments = [list(train_episodes(args, args.lambda_value, true_online_updates))]
    else:
        ordinary = trace_frames(route, args.alpha, args.gamma, args.lambda_value)
        true_online = trace_frames(route, args.alpha, args.gamma, args.lambda_value, true_online_updates)
        experiments = [[TraceEpisode(route, ordinary)], [TraceEpisode(route, true_online)]]

    if screen is None:
        if args.train:
            episodes = experiments[0]
            for number, episode in enumerate(episodes, start=1):
                print(f"\nEpisode {number}/{len(episodes)} · {episode_outcome(episode)}")
                print_trace(episode, args.epsilon, describe_update)
            goals = sum(episode.route[-1].terminal == "G" for episode in episodes)
            print(f"\nGoals {goals}/{len(episodes)}")
        else:
            print_comparison(experiments[0][0], experiments[1][0])
        return

    def draw_episode(screen, episode, index, selected, episode_number, first_goal):
        return draw(screen, args, episode, index, selected, episode_number, first_goal)

    browse_episodes(screen, experiments, 0 if args.train else 1, draw_episode)


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--lambda", dest="lambda_value", type=float, default=0.9, help="trace parameter")
    parser.add_argument("--alpha", type=float, default=0.2, help="learning rate")
    parser.add_argument("--gamma", type=float, default=0.95, help="discount factor")
    parser.add_argument("--train", action="store_true", help="learn with epsilon-greedy moves")
    parser.add_argument("--episodes", type=int, default=12, help="training episodes with --train")
    parser.add_argument("--epsilon", type=float, default=0.2, help="exploration probability with --train")
    parser.add_argument("--seed", type=int, default=7, help="random seed with --train")
    parser.add_argument("--auto", action="store_true", help="print updates without pausing")
    args = parser.parse_args()
    if args.episodes < 1:
        parser.error("--episodes must be at least 1")
    for name, value in (("lambda", args.lambda_value), ("alpha", args.alpha),
                        ("gamma", args.gamma), ("epsilon", args.epsilon)):
        if not 0 <= value <= 1:
            parser.error(f"--{name} must be between 0 and 1")

    route = () if args.train else comparison_route()
    if not args.train and not route:
        parser.error(f"No safe route from the start to the goal within {STEP_LIMIT} moves.")
    run_terminal(display, args, route)


if __name__ == "__main__":
    main()
