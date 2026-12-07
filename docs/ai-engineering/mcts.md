---
title: "Monte Carlo Tree Search"
---

# Monte Carlo Tree Search (MCTS)

> MCTS allows to explore a tree and find the best action to take in a given state without:
>
> - having to explore the entire tree
> - having a "smart" heuristic to evaluate the quality of a state

## Basic Principle

MCTS works in four steps -> `SERB`:

1. **Selection**: Starting from the root node, select based on a criterion (e.g., UCB1) among the child nodes until a leaf node is reached.
2. **Expansion**: If current node is not a terminal state and has not been visited before, create a child for each possible action from this state. (Current becomes the first new child node)
3. **Rollout**: From the current node, simulate a random playout until a terminal state is reached. Result = win/loss/draw.
4. **Backpropagation**: Go back from the terminal state to the root node, updating every node with `+1` for the visit-counter and `+result` for the Q-value.

You then repeat this process for a number of iterations. The best action to take is the one with the most visits from the root node.

-> So this process needs to be done after EVERY action. But the Sub-Tree can be reused for the next action.

### Process as a diagram

![MCTS Process](./assets/mcts.png)

### UCB1 Formula

The UCB1 score (Upper Confidence Bound) is used to balance explorationa and exploitation when selecting child nodes. It is calculated as follows:

$$UCB1(S_i) = \frac{Q(S_i)}{N(S_i)} + c \cdot \sqrt{\frac{2 \cdot \ln(N)}{N(S_i)}}$$

- `Q(S_i)` = total reward of the child node `S_i` (sum of all results from rollouts)
- `N(S_i)` = number of visits to the child node `S_i`
- `N` = number of total visits to ANY action! (So it increments with every iteration)
- `c` = exploration parameter (higher = more exploration, lower = more exploitation) -> often set to $\sqrt{2}$
