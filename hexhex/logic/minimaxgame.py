# Our implementation of batched minimax with pruning for HexHex.

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributions.categorical import Categorical
from hexhex.utils import utils
from dataclasses import dataclass, field
from typing import Optional, List

SEED = 13
torch.manual_seed(SEED)

@dataclass
class Node:
    board: any  # Replace `any` with the actual board class type
    move_idx: Optional[int]
    optimal_move_idx: Optional[int]
    value: float
    parent_idx: Optional[int]

class MinimaxHexGame:
    def __init__(self, board, model, top_k=8, batch_size=64):
        self.top_k = top_k  # Number of top moves to consider for pruning
        self.board = board
        self.model = model
        self.batch_size = batch_size

    def minimax(self, depth):
        """
        Perform minimax search with pruning to the top K moves in batches.
        
        Args:
            depth: Depth to which the search should be performed.
            
        Returns:
            best_move: The position of the best move.
        """
        # nodes[d] will hold a list of Node at depth d
        nodes = [[] for _ in range(depth + 1)]
        nodes[0].append(Node(self.board, None, None, float('-inf'), None))

        # Expansion from depth = 0 to depth = d-1
        for d in range(depth):
            # Gather nodes at this depth that are not already terminal
            eval_nodes_indices = []
            eval_nodes = []
            for idx, node in enumerate(nodes[d]):
                if node.board.winner:
                    # Terminal node
                    node.value = float('inf') if self.is_maximizing(d) else float('-inf')
                else:
                    eval_nodes_indices.append(idx)
                    eval_nodes.append(node)

            if len(eval_nodes) == 0:
                break

            # Compute move ratings for each node
            board_tensors = torch.stack([n.board.board_tensor for n in eval_nodes], dim=0).to(utils.device)
            outputs = []
            with torch.no_grad():
                for start in range(0, len(board_tensors), self.batch_size):
                    end = min(start + self.batch_size, len(board_tensors))
                    batch = board_tensors[start:end]
                    batch_output = self.model(batch) 
                    outputs.append(batch_output)
            outputs = torch.cat(outputs, dim=0)

            # For each node, find top K moves and expand
            for i, node_idx in enumerate(eval_nodes_indices):
                node = nodes[d][node_idx]
                output_tensor = outputs[i]
                output_tensor = output_tensor.squeeze(0) if output_tensor.dim() > 1 else output_tensor
                top_move_indices = torch.topk(output_tensor, self.top_k).indices
                # Filter out illegal moves
                top_move_indices = top_move_indices[output_tensor[top_move_indices] > -100]

                for move_idx in top_move_indices:
                    move_idx = move_idx.item()
                    move = utils.correct_position1d(move_idx, node.board.size, node.board.player)
                    new_board = node.board.set_stone_immutable(move)
                    nodes[d + 1].append(Node(
                        board=new_board,
                        move_idx=move_idx,
                        optimal_move_idx=None,
                        value=float('-inf') if self.is_maximizing(d + 1) else float('inf'),
                        parent_idx=node_idx,
                    ))

        # Evaluate leaf nodes
        leaf_nodes = nodes[depth]
        eval_leaf_indices = [i for i, node in enumerate(leaf_nodes) if not node.board.winner]
        if len(eval_leaf_indices) > 0:
            leaf_tensors = torch.stack([leaf_nodes[i].board.board_tensor for i in eval_leaf_indices], dim=0).to(utils.device)
            leaf_outputs = []
            with torch.no_grad():
                for start in range(0, len(leaf_tensors), self.batch_size):
                    end = min(start + self.batch_size, len(leaf_tensors))
                    batch = leaf_tensors[start:end]
                    batch_output = self.model(batch)
                    leaf_outputs.append(batch_output)
            leaf_outputs = torch.cat(leaf_outputs, dim=0)

            for i, node_idx in enumerate(eval_leaf_indices):
                node = leaf_nodes[node_idx]
                node.value = leaf_outputs[i].max().item()
                node.value = node.value if self.is_maximizing(depth) else -node.value
        
        # If some leaf nodes were terminal (winner set), set their value accordingly
        for node in leaf_nodes:
            if node.board.winner:
                # Assign terminal values based on winner
                node.value = float('inf') if node.board.winner == self.board.player else float('-inf')

        # Backpropagate the values
        for d in range(depth, 0, -1):
            for node in nodes[d]:
                if node.parent_idx is not None:
                    parent_node = nodes[d - 1][node.parent_idx]
                    if self.is_maximizing(d - 1):
                        if node.value > parent_node.value:
                            parent_node.value = node.value
                            parent_node.optimal_move_idx = node.move_idx 
                    else:
                        if node.value < parent_node.value:
                            parent_node.value = node.value
                            parent_node.optimal_move_idx = node.move_idx

        correct_position = utils.correct_position1d(nodes[0][0].optimal_move_idx, self.board.size, self.board.player)
        return correct_position

    def is_maximizing(self, depth):
        return depth % 2 == 0

    def make_minimax_move(self, depth=3):
        """
        Make a move using minimax with pruning.
        
        Args:
            depth: Depth to search in the minimax tree.
        
        Returns:
            best_move: The position of the best move.
        """
        best_move = self.minimax(depth)
        switched, best_move = self.board.set_stone(best_move)
        return best_move, switched
