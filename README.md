# Reinforcement learning hello world

A small agent learns to walk from `S` to `G` by trying moves and observing their rewards. You can run the training in a terminal and navigate the same grid yourself.

## Run it

Use Python 3. No packages to install.

```sh
python3 gridworld.py
python3 gridworld.py --play
```

```text
. . . G
. # # .
. X . .
S . . .
```

`S` is the start, `G` is the goal, `X` is a trap, and `#` is a wall. Reaching the goal pays **+1** and falling into the trap pays **−1**. Every other move costs **0.04**, including attempts to walk into a wall or off the grid. An episode starts at `S` and runs until the goal, the trap, or the 60-move limit. In play mode, use `w`, `a`, `s`, and `d`, pressing Enter after each move. Use `q` to quit.

## How the agent learns

The **state** is the current square. The **actions** are the four directions. The agent starts with a table of zeros, one **Q-value** for each combination of square and action. A Q-value estimates how much discounted reward the agent can collect if it takes that action and then follows the best moves it knows. A **policy** is the rule it uses to choose a move.

During training, the agent takes a random move with probability **ε** (epsilon) and otherwise picks the move with the highest Q-value. Ties are broken randomly. After each move, it updates one entry in the table.

```text
target = reward + gamma × best Q-value at the next square
Q[old square, action] += alpha × (target − Q[old square, action])
```

**Gamma** controls how much future rewards count. **Alpha** controls how far the old estimate moves toward the target. The goal and trap use the immediate reward alone because the task ends there. The move limit caps the rollout, so a nonterminal square still contributes its estimated future value on the last update.

Suppose the agent is just left of the goal, and its Q-value for moving right is `0`. Stepping right pays `+1` and ends the task. With the default alpha of `0.2`, the entry becomes `0 + 0.2 × (1 − 0) = 0.2`. On a later visit, moving *toward* that square can receive a higher estimate because that square now has a valuable move. This is how a reward at the end of a route can influence choices several squares away.

## Read the output

At each checkpoint, the script pauses training and runs 100 **greedy** attempts, choosing the highest-valued move each time and breaking ties randomly. It reports how many attempts hit the goal, the trap, or the move limit, plus the mean sum of rewards before discounting. Evaluation leaves the Q-table alone.

With the default seed, the agent goes from **13 successes out of 100** before training to **100 out of 100** after 500 training episodes. The final example route takes six moves and earns `5 × (−0.04) + 1 = 0.80`. The printed arrows show the preferred move at each square, including the starting square at bottom left. `?` marks a tie. The four Q-values printed below the map show how the agent ranks its first move.

Look at episodes 5 and 20 in the default run. All evaluation attempts time out at those checkpoints. The agent can learn to avoid a trap before it has learned a sequence that reaches the goal. Early greedy choices can keep it in place or send it around a loop.

## Experiments

1. **Play before training.** Try `python3 gridworld.py --play`. Find a six-move route, then try `d`, `w` from the start to see the trap's reward. What does a blocked move cost?
2. **Watch the first updates.** Hold the seed fixed and compare the policy and starting Q-values after 0, 5, and 20 training episodes.

   ```sh
   python3 gridworld.py --episodes 0
   python3 gridworld.py --episodes 5
   python3 gridworld.py --episodes 20
   ```

3. **Turn off credit from future rewards.** Run `python3 gridworld.py --gamma 0`. Compare the starting Q-values and timeout count against the default run. Every move from the start pays the same immediate reward. What information would let the agent prefer up?
4. **Change exploration.** Compare `python3 gridworld.py --episodes 100 --epsilon 0` with the same command using `--epsilon 1`. Repeat with `--seed 12`. With epsilon `0`, ties and the penalty on visited moves can still lead the agent to try alternatives. With epsilon `1`, training moves are random, but each update still uses the best estimated move from the next square. What does the separately evaluated greedy policy learn in each case?
5. **Change the environment.** In `gridworld.py`, move `X` from the third row's second column to its first column. Predict the new shortest safe route, then retrain and check the arrows.

Run `python3 gridworld.py --help` to see all the settings. Read `step()` for the environment rules and `train_episode()` for the learning update.

## Step through Q-learning in the terminal

Run the walkthrough in a macOS or Linux terminal with Python 3.10 or later. It uses Python's built-in `curses` library and fits in a standard 80 × 24 terminal.

```sh
python3 q_learning_walkthrough.py
```

Press **Enter** to advance through action selection, the observed reward, the target calculation, and the Q-value update. The formula panel plugs in the actual numbers, and the full table highlights the cell being updated. Press **N** to jump to the update for the current move, or **Q** to quit.

Use `--episodes 3` to follow the same table across three episodes. Pass `--alpha`, `--gamma`, `--epsilon`, or `--seed` to experiment with the same parameters as the original example. To print each move's calculations and updated table without pausing, add `--auto`.

## Q-learning formula and algorithm

`Q[s, a]` is the table entry for taking action `a` in state `s`. In this grid, a state is a square and an action is a direction. After taking `a`, the agent observes a reward `r` and a new state `s_next`. It then updates one entry.

```text
target = r + γ × max over moves a_next of Q[s_next, a_next]
Q[s, a] ← Q[s, a] + α × (target − Q[s, a])
```

The maximum looks at the highest Q-value in the next square's row. The difference `target − Q[s, a]` is how far the current estimate is from the target. At the goal or trap, the target is simply `r` because there are no more moves in the task. The 60-move limit ends the episode after the update. If the last move lands on an ordinary square, the update still includes that square's best Q-value.

### Parameters

| Parameter | Default | What it controls |
| --- | --- | --- |
| `α` (alpha), `--alpha` | `0.2` | The learning rate. Each update closes 20% of the gap between the current Q-value and the target. At `0`, the estimate stays fixed. At `1`, the target replaces the old estimate. |
| `γ` (gamma), `--gamma` | `0.95` | The discount factor. A reward one step beyond the immediate reward gets weight `0.95`, and one two steps beyond gets weight `0.95²`. At `0`, only the immediate reward contributes to the target. At `1`, future rewards receive full weight. |
| `ε` (epsilon), `--epsilon` | `0.2` | The probability of choosing a move uniformly at random during training. Otherwise, the agent picks a highest-valued move and breaks ties randomly. At `0`, its choices are always greedy. At `1`, every training move is sampled randomly. |

Each of these three parameters accepts values from `0` to `1`. `--episodes` sets the number of training episodes (default `500`), and `--seed` sets the random seed (default `7`) so you can repeat a run.

### Training pseudocode

```text
Set Q[s, a] = 0 for every square where the agent can act and every move

For each training episode:
    s = starting square

    For up to 60 moves:
        With probability ε, pick a uniformly random move a
        Otherwise, pick the move a with the highest Q[s, a]
            (break ties randomly)

        Take a and observe reward r and next square s_next
        target = r

        If s_next is neither the goal nor the trap:
            target = r + γ × highest Q-value at s_next

        Q[s, a] = Q[s, a] + α × (target − Q[s, a])

        If s_next is the goal or the trap:
            End this episode

        s = s_next
```

For example, if moving right reaches the goal for `+1`, that move's target is `1` every time. With `α = 0.2`, the first update takes its Q-value from `0` to `0.20`. The second update closes 20% of the remaining `0.80` gap, taking it to `0.36`. During evaluation, the agent always picks a highest-valued move, breaks ties randomly, and leaves the table unchanged.
