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

![Gridworld play mode after two moves up, with the current grid and cumulative reward visible](docs/screenshots/gridworld-play.png)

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

![Gridworld training output with evaluation checkpoints, the learned policy, and a six-move route](docs/screenshots/gridworld-training.png)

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

![Q-learning walkthrough at the first update, with the grid, formula, and changed Q-value highlighted](docs/screenshots/q-learning.png)

Press **Enter** to advance through action selection, the observed reward, the target calculation, and the Q-value update. The grid above the Q-table marks the agent with `@` and moves the marker when you reach **Observe the result**. The formula panel plugs in the actual numbers, and the full table highlights the cell being updated. Press **N** to jump to the update for the current move, or **Q** to quit.

The walkthroughs label each square `(x,y)`, with `x` increasing to the right and `y` increasing downward from `(0,0)` in the top-left corner. The tables separate action columns with vertical lines and add horizontal row lines when the terminal has room.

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

### How epsilon picks a move

Each time the agent chooses a move, it draws a random number from `0` up to `1` and compares it with epsilon. With the default `ε = 0.2`:

- A roll of `0.12` is below epsilon, so the agent **explores** by picking uniformly among all four directions.
- A roll of `0.73` is at or above epsilon, so the agent makes a **greedy** choice by picking a direction with the highest Q-value. If several directions tie, it picks randomly among them.

If **up** is the only highest-valued direction, it gets picked **85%** of the time. The greedy branch contributes `80%`, and the random branch contributes `20% × 1/4 = 5%` because it can also pick **up**.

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

## SARSA walkthrough

SARSA uses the same grid and Q-table. Its name stands for **state, action, reward, next state, next action**.

```sh
python3 sarsa_walkthrough.py
```

![SARSA walkthrough on move five, using an exploratory next action to calculate the target](docs/screenshots/sarsa.png)

The display has the same grid and controls. **Enter** advances through the four stages, **N** jumps to the update, and **Q** quits. In **Compute the target**, the walkthrough shows how the next action was picked and underlines its Q-value. On the following move, **Choose a move** shows that the action was carried forward. Both walkthroughs accept `--alpha`, `--gamma`, `--epsilon`, `--episodes`, `--seed`, and `--auto`.

### Formula and action selection

After observing `r` and `s_next`, SARSA picks `a_next` using its epsilon-greedy policy. With probability `ε`, it picks uniformly among the four moves. Otherwise, it picks a move with the highest Q-value, breaking ties randomly. It uses the value of the chosen move in the target and carries that same action forward to execute on the next turn.

```text
SARSA target      = r + γ × Q[s_next, a_next]
Q-learning target = r + γ × max over moves b of Q[s_next, b]

Both update Q[s, a] ← Q[s, a] + α × (target − Q[s, a])
```

SARSA is **on-policy** because the target follows the same policy that generates the agent's moves, including exploration. Q-learning is **off-policy** because its target assumes a greedy next move even while the agent explores during training. For both algorithms, the goal or trap ends the task and the target is simply `r`. At the 60-move limit, SARSA still samples a next action for the target on a nonterminal square, then resets for the next episode.

### Training pseudocode

```text
Set Q[s, a] = 0 for every square where the agent can act and every move

For each episode:
    s = starting square
    a = epsilon-greedy move at s

    For up to 60 moves:
        Take a and observe reward r and next square s_next
        target = r

        If s_next is neither the goal nor the trap:
            a_next = epsilon-greedy move at s_next
            target = r + γ × Q[s_next, a_next]

        Q[s, a] = Q[s, a] + α × (target − Q[s, a])

        If s_next is the goal or the trap:
            End this episode

        s, a = s_next, a_next
```

Try `python3 sarsa_walkthrough.py --seed 12 --epsilon 0.5 --auto` and look at moves 5 and 6. On move 5, SARSA picks **up** at the next square through exploration. Its Q-value is `−0.008`, so the target is `−0.04 + 0.95 × (−0.008) = −0.0476`. Q-learning would use the best Q-value at that same square (`0`), giving a target of `−0.04`. Move 6 confirms that SARSA follows through and moves **up**.

## Compare 1-step and 3-step SARSA

```sh
python3 sarsa_comparison.py
```

![Side-by-side 1-step and 3-step SARSA tables and formulas at the goal, showing one versus three changed entries](docs/screenshots/sarsa-step-comparison.png)

Both Q-tables start at zero and update along the same scripted route, `↑ ↑ ↑ → → →` on the original grid. Holding the route fixed lets you see the effect of the update length while both algorithms observe the same moves and rewards.

Press **Enter** or **→** to move forward, **←** to go back, **G** to jump to the first goal, or **Q** to quit. The side-by-side tables highlight values that changed on that move. The panel above them shows the targets used in those updates. Add `--auto` for a text trace with the old and new values, or change `--alpha` and `--gamma` to experiment.

The bottom algorithm panels show each method's steps, target formula, and the current move's Q-value changes. On a standard 24-row terminal, press **F** to switch between the Q-tables and the algorithm panels. With at least 38 rows, you can see both at once.

1-step SARSA updates after every move. 3-step SARSA waits for three rewards before updating the earliest pending move. If the route continues, it adds `γ³ × Q(s₃, a₃)` using the action on the shared route. At the goal, it updates all remaining moves using the rewards through the end of the episode.

With `α = 0.2` and `γ = 0.95`, the goal move changes these entries. The square labels match the walkthrough’s `(x,y)` display.

| Q-table entry | 1-step value after the goal | 3-step value after the goal |
| --- | ---: | ---: |
| `(0, 0)`, right | −0.008, unchanged on this move | **+0.1649** |
| `(1,0)`, right | −0.008, unchanged on this move | **+0.182** |
| `(2,0)`, right | **+0.200** | **+0.200** |

For `(0, 0)`, the 3-step target includes two move costs and the goal reward. It is `−0.04 + 0.95 × (−0.04) + 0.95² × 1 = 0.8245`. The old Q-value is zero, so the update gives `0.2 × 0.8245 = 0.1649`.

## SARSA(λ) and eligibility traces

```sh
python3 sarsa_lambda_walkthrough.py
```

![SARSA lambda walkthrough at the goal with lambda set to 0.9, showing eligibility weights and changed Q-values](docs/screenshots/sarsa-lambda.png)

The walkthrough replays the same route to the goal. The left table highlights Q-values changed by the current move, and the right table shows the eligibility weights used in that update. Press **Enter** or **→** to advance, **←** to go back, **G** to jump to the goal, and **Q** to quit. Press **1**, **2**, or **3** to compare `λ = 0`, `0.5`, and `0.9` on the same move. The walkthrough opens at `λ = 0.5`. Use `--lambda 0.8` for a custom value or `--auto` for a text trace.

### How the update works

SARSA(λ) computes the same one-step prediction error as SARSA. An **eligibility trace** is a weight for each square and action. That weight controls how much of the current error goes into the corresponding Q-value. This version uses **accumulating traces**. Every visit adds `1` to whatever trace remains from previous visits.

```text
At the start of the episode, set every trace e[x, b] to 0

After taking action a at square s:
    target = r + γ × Q[next square, next action]
    At the goal or trap, target = r
    δ = target − Q[s, a]

    For every square x and action b: e[x, b] ← γ × λ × e[x, b]
    e[s, a] ← e[s, a] + 1
    For every square x and action b: Q[x, b] ← Q[x, b] + α × δ × e[x, b]
```

In the fixed-route walkthrough, the next action is the next move on the route. In training mode, the next action comes from the epsilon-greedy policy. The agent uses that action in the target and then executes it on the following move.

### How the decay works

The decay multiplies an old trace by **`γ × λ` on each move**. Without another visit, a trace that starts at `1` falls to `(γ × λ)^k` after `k` moves. Gamma still discounts the future Q-value in the target. Lambda controls how long earlier moves stay eligible for the current update.

At `γ = 0.95` and `λ = 0.9`, the multiplier is `0.855`. A trace retains `85.5%` of its previous value on each move, so it goes `1 → 0.855 → 0.731025` after two moves. With `λ = 0.5`, the same trace falls to `0.225625`. With `λ = 0`, old traces are cleared before the current move receives weight `1`, which gives ordinary 1-step SARSA.

Press **G** and switch among the presets. The agent moved right from `(0, 0)` two moves before the goal. On the goal move, the prediction error is `+1`. With `α = 0.2`, this adds `0.2 × 1 × 0.731025 = 0.146205` to that earlier move’s Q-value at `λ = 0.9`, compared with `0.045125` at `λ = 0.5` and `0` at `λ = 0`.

### Train the agent to find its own route

```sh
python3 sarsa_lambda_walkthrough.py --train
```

![SARSA lambda training at its first goal in episode four, with the exploratory move and trace table visible](docs/screenshots/sarsa-lambda-training.png)

The fixed-route demo uses breadth-first search with access to the whole grid to find a shortest safe route. Training mode skips that search. All Q-values begin at zero. From the current square, the agent picks a random direction with probability `ε` and otherwise picks a direction with the highest Q-value, breaking ties randomly. The rewards from trying moves change the Q-values, so later episodes can favor directions that helped it reach the goal. The display labels each move as **Explore** or **Greedy**.

An episode ends at the goal, the trap, or the 60-move limit. The Q-table carries over and the eligibility traces reset. At a move limit on an ordinary square, the last update still uses the next action’s Q-value before the reset.

Use **E** and **P** to jump to the start of the next or previous episode. **G** jumps to the first goal in the run. The default seed hits the trap in episode 1 and first reaches the goal in episode 4. Try `--seed 12` or `--epsilon 0.5` to see different routes, or add `--auto` to print the trajectory and outcome of each episode. Training defaults to 12 episodes at `λ = 0.5`. You can change these with `--episodes` and `--lambda`.

## Expected SARSA walkthrough

```sh
python3 expected_sarsa_walkthrough.py
```

![Expected SARSA walkthrough on move two, showing action probabilities, weighted Q-values, and three targets](docs/screenshots/expected-sarsa.png)

Press **Enter** to advance one stage, **N** to jump to the update, or **Q** to quit. At **Compute the target**, each row shows one possible action at the next square, its probability `π(a)`, its Q-value, and their product. The two targets below show what SARSA and Q-learning would compute from the same reward and Q-table. Only the Expected SARSA target updates the table. The SARSA comparison uses a separate random sample so it leaves the training agent’s choices independent of the comparison.

The agent learns by exploring the grid, starting from a zero Q-table. Use `--episodes 3` to watch it carry the table into new episodes, or add `--auto` for the full text trace.

### How to calculate the expectation

Expected SARSA uses the average Q-value of the next square, weighted by the probability of each action under the agent’s policy.

```text
Expected next value = Σ over actions b of π(b | s_next) × Q[s_next, b]
Target              = r + γ × expected next value
Q[s, a]             ← Q[s, a] + α × (target − Q[s, a])
```

Under the walkthrough’s epsilon-greedy policy, every direction gets probability `ε / 4` from exploration. If `k` directions tie for the highest Q-value, each of those directions also gets `(1 − ε) / k` from the greedy branch. Equivalently, the expected next value is `(1 − ε) × highest Q + ε × mean Q`. The walkthrough uses the full probabilities in its calculations and rounds the numbers on screen.

| Algorithm | Next-square value used in the target |
| --- | --- |
| SARSA | Q-value of one next action sampled from the policy |
| Expected SARSA | Probability-weighted Q-value of all next actions |
| Q-learning | Highest Q-value at the next square |

By averaging over the next action, Expected SARSA removes the variation caused by drawing one action for the target. The agent still explores when it actually moves. This example is **on-policy** because the probabilities in the target come from the same epsilon-greedy policy the agent follows. At the goal or trap all three targets are just the reward. At the 60-move limit, an ordinary square still contributes its expected next value before the episode resets.

### Work through move two

The default seed `123` starts by moving up, so `Q[(0,3), up]` becomes `−0.008`. On move two, the agent returns to `(0,3)` and gets `−0.04`. At that square, the three other directions tie at zero. With `ε = 0.2`, up gets `5%` probability and each tied direction gets `5% + 80% / 3`.

The weighted next value is `0.05 × (−0.008) = −0.0004`. With `γ = 0.95`, the Expected SARSA target is **`−0.04038`**. The comparison sample picks up, so SARSA’s target is `−0.0476`. Q-learning uses the highest next Q-value, `0`, giving a target of `−0.04`. With `α = 0.2` and an old value of zero, the Expected SARSA update sets `Q[(0,2), down]` to `−0.008076`.

Try `--epsilon 0` to see the Expected SARSA and Q-learning targets agree on each displayed move. Try `--epsilon 1` to see the target use the simple average of the four Q-values.

## True Online SARSA(λ)

```sh
python3 true_online_sarsa_walkthrough.py
```

![True Online SARSA lambda on the second wall bump, showing the Dutch trace and prediction correction](docs/screenshots/true-online-sarsa.png)

Both learners start with zero Q-values and follow the same eight moves on the original grid. The first two moves go left into the boundary from `(0,3)`, so they revisit the same square-action pair. The remaining six moves lead to the goal. Press **Enter** or **→** to advance, **←** to go back, **1** to see accumulating-trace SARSA(λ), **2** to see True Online SARSA(λ), or **G** to jump to the goal. Switching methods keeps your place on the route. The left table highlights every Q-value changed on the current move. The right table highlights the current move’s eligibility trace.

The implementation is the one-hot, tabular version of Algorithm 3 in [True Online Temporal-Difference Learning](https://www.jmlr.org/papers/v17/15-599.html). See [the paper’s pseudocode on page 15](https://www.jmlr.org/papers/volume17/15-599/15-599.pdf#page=15).

### How it connects the earlier examples

There are two decisions to keep separate. The first is **which estimate to use at the end of a return**. Q-learning uses the highest next Q-value. SARSA uses the next action it sampled and will take. Expected SARSA averages over the policy’s possible next actions. True Online SARSA still uses the sampled next action, just like ordinary SARSA.

The second decision is **how to assign credit across time**. One-step SARSA uses the next reward and a Q-value estimate. Three-step SARSA uses three observed rewards, then bootstraps from the action three moves ahead if the episode continues. A λ-return blends one-step, two-step, and longer returns, with `λ` controlling how much weight goes to the longer ones.

This gives two ways to describe the same learning goal:

- The **forward view** builds a target for a visited square-action pair using the rewards that have arrived since that visit. If there are `m` observed steps available, it gives the `n`-step return weight `(1 − λ) × λ^(n−1)` for `n < m`, and gives the longest available return the remaining weight `λ^(m−1)`. The longest return bootstraps from the next sampled action if the task is still going. At the goal or trap it ends with the last reward. For example, with three rewards available and `λ = 0.9`, the weights are `0.10`, `0.09`, and `0.81`.
- The **backward view** starts with the newest one-step prediction error and uses eligibility traces to send that error back to earlier moves. The ordinary accumulating-trace demo approximates the online forward view. True Online SARSA uses a Dutch trace and a correction for changing Q-values. With a tabular representation, those updates give exactly the same Q-table after each move as recomputing the online forward view over the observed episode prefix. [True Online Temporal-Difference Learning, Sections 3 and 4](https://www.jmlr.org/papers/v17/15-599.html)

The online forward view can revise an earlier target whenever a new reward arrives. It needs only the rewards observed so far. The trace implementation makes the equivalent update directly, without replaying every earlier transition after each move.

### The Dutch trace and Q-value correction

Treat each square-action pair as a cell `i` in the Q-table. A **one-hot feature** for the move just taken has value `1` at that cell and `0` everywhere else. Call this indicator `active[i]`. Here is the tabular update in the order the program applies it.

```text
At the start of each episode, clear all traces and set Qold = 0

Take the current action and observe reward r and the next square
Sample the next action if the task continues
Qnow  = the current move's Q-value before the update
Qnext = the next action's Q-value before the update (0 at goal or trap)
δ     = r + γ × Qnext − Qnow
c     = Qnow − Qold

increment = 1 − α × γ × λ × old trace of the current move
For each cell i:
    e[i] ← γ × λ × e[i] + increment × active[i]
    Q[i] ← Q[i] + α × (δ × e[i] + c × (e[i] − active[i]))

Qold ← the Qnext saved before this update
Carry the sampled next action into the next move
```

**What changes in the trace.** Both versions decay the old trace by `γ × λ`. Accumulating SARSA then adds `1` to the current cell. The Dutch trace adds `1 − α × γ × λ × old_trace` there. A fresh cell with zero trace still gets `1`. Revisiting a cell whose trace is still active gives it a smaller increment.

**What `Qold` remembers.** On the previous move, you already looked up the value of the action that is now being taken. The previous update may have changed that value. `c` measures the difference between the current value and the saved prediction. The correction uses the trace weights and subtracts the current cell’s one-hot term. Saving `Qnext` before updating the table is what lets the next step measure that difference.

**Why `λ = 0` recovers one-step SARSA.** With zero decay, the current cell has trace `1` and every other cell has trace `0`. The trace and the one-hot indicator are equal, so the correction vanishes. The remaining update is `Qnow ← Qnow + α × δ`.

### Work through the two wall bumps

The defaults are `α = 0.2`, `γ = 0.95`, and `λ = 0.9`, so the decay multiplier is `0.855`. The first bump earns `−0.04`. Both methods give the left action at `(0,3)` a trace of `1` and a Q-value of `−0.008`.

On the second bump, that cell already has a trace of `1`. The accumulating trace becomes `0.855 + 1 = 1.855`. The Dutch increment is `1 − 0.2 × 0.855 × 1 = 0.829`, so the Dutch trace becomes `0.855 + 0.829 = 1.684`. The saved prediction is `0` and the current Q-value is `−0.008`, so `c = −0.008`. The next action is up and its Q-value is still `0`, giving `δ = −0.04 − (−0.008) = −0.032`.

True Online SARSA changes the current Q-value by `0.2 × [−0.032 × 1.684 − 0.008 × (1.684 − 1)] = −0.011872`. The accumulating update gives `0.2 × (−0.032) × 1.855 = −0.011872`. Both reach the same Q-value on this move, even though their traces differ.

| After move | Accumulating trace for `(0,3)` left | Dutch trace | Accumulating Q | True online Q |
| --- | ---: | ---: | ---: | ---: |
| 1, first bump | 1 | 1 | −0.008 | −0.008 |
| 2, second bump | 1.855 | 1.684 | −0.019872 | −0.019872 |
| 3, first move up | 1.586025 | 1.43982 | −0.0325602 | −0.03139056 |

On move three, the agent moves up. The old left action still receives an update because its trace remains active. Its two trace weights differ, so its Q-values are now different too. Run `python3 true_online_sarsa_walkthrough.py --auto` to see the stored prediction, correction, and watched Q-value at every move, or add `--lambda 0` to check that the two learners agree throughout.

### Train with epsilon-greedy exploration

```sh
python3 true_online_sarsa_walkthrough.py --train
```

![True Online SARSA lambda training at the first goal, showing the episode and trace updates](docs/screenshots/true-online-sarsa-training.png)

Training mode starts from zero Q-values and chooses actions using epsilon-greedy exploration. Press **E/P** to switch episodes and **G** to see the first goal if the agent reaches one. The default run reaches its first goal in episode four. There are 12 episodes by default. Try `--episodes 25 --epsilon 0.1 --seed 12` to watch another run, or add `--auto` for the move-by-move trace.

The Q-table persists across episodes. Both the eligibility traces and `Qold` reset at each start. The goal or trap has no next Q-value. A 60-move time limit is a cutoff in the demo, so its last update can still bootstrap from a nonterminal square before the reset. The fixed route is the experiment for comparing the two update rules under identical experience. Training mode shows how the True Online learner’s own decisions change as its Q-table changes.
