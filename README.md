# Hex MCTS Agent

A competitive game-playing agent for Hex on a 13x13 board, combining Monte Carlo Tree Search with a convolutional value network and batched minimax search.

Group project, 2024.

## The game

Hex has two properties that make it a good reinforcement learning target and a hard search problem. There are no draws, so every game produces a decisive signal for both players. And the branching factor is large: 169 legal opening moves, decreasing by one per turn. Exhaustive search is hopeless, so the agent has to combine learned evaluation with selective search.

## Architecture

**Value network.** An 18 layer convolutional network with 64 channels, batch normalisation and skip connections. Rather than the separate policy and value heads of AlphaGo Zero, it uses a single head that outputs a rating per legal move, interpretable as the win probability if that move is played.

**Symmetry exploitation.** Hex is invariant under 180 degree board rotation. The model wrapper evaluates each position under multiple symmetries and combines the results, which is free accuracy at inference time: the same weights, more evidence per position.

**Monte Carlo Tree Search.** Search is guided by network evaluations rather than random rollouts, concentrating simulations on lines the network already rates highly.

**Batched minimax with pruning.** A separate search implementation that evaluates positions in batches on the GPU. Classical minimax evaluates one node at a time, which wastes a GPU almost entirely, since the cost of a forward pass is dominated by launch overhead rather than the arithmetic. Batching sibling positions into a single pass is what makes depth affordable here.

**TorchScript compilation.** The agent traces the network with `torch.jit.trace` at construction time. Under tournament time controls, Python interpreter overhead on the forward pass is a real cost, and tracing removes it.

## What is ours and what is not

This project builds on [harbecke/HexHex](https://github.com/harbecke/HexHex), an AlphaGo Zero style Hex agent released under GPL v3. Every file states its origin in a header comment.

**Adapted from upstream:** board representation, game logic, network architecture, model and data creation, the MCTS game loop.

**Written by our group:**

- `HexHexMCTS.py`, the tournament agent, wiring search to the competition interface and adding TorchScript compilation
- `hexhex/logic/minimaxgame.py`, batched minimax with alpha-beta pruning, evaluating candidate positions in GPU batches

## Repository layout

```
HexHexMCTS.py               Tournament agent entry point
config.ini                  Search and model configuration
models/model.pt             Trained network weights
hexhex/
  logic/hexboard.py         Board state and move representation
  logic/hexgame.py          Game loop
  logic/mctsgame.py         Monte Carlo Tree Search
  logic/minimaxgame.py      Batched minimax with pruning
  model/hexconvolution.py   Convolutional network and symmetry wrapper
  training/train.py         Supervised training
  training/repeated_self_training.py   Self play training loop
  creation/                 Model and dataset creation
  utils/                    Loading, logging, losses
```

## Running it

```bash
pip install -r requirements.txt
```

The agent expects a tournament harness that provides `AgentBase`, `Board`, `Colour` and `Move`. To train from scratch instead, use `hexhex/training/repeated_self_training.py`, which alternates self play data generation with network updates.

A GPU is effectively required. Self play data generation, not weight updates, dominates the cost.

## Licence

GPL v3, inherited from the upstream project. Copyleft, so any distributed derivative must also be GPL v3 with source available.

## Credit

Group project. The team collaborated on search design, training and evaluation.
