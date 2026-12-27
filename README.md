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
