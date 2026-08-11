# Our implementation of the HexHexMCTS agent

import torch
from random import choice

from src.AgentBase import AgentBase
from src.Board import Board
from src.Colour import Colour
from src.Move import Move

from hexhex.utils.utils import load_model

from configparser import ConfigParser

from hexhex.logic.hexboard import Board
from hexhex.logic.mctsgame import MCTSGame
from hexhex.utils.utils import load_model
from hexhex.logic.hexboard import to_move


class HexHexMCTS(AgentBase):
    def __init__(
            self,
            colour: Colour
        ):
        super().__init__(colour)

        self.config = ConfigParser()
        self.config.read('config.ini')
        original_model = load_model(f'models/model.pt', rotation_model=True)

        # Extract board_size before tracing the model
        self.board_size = original_model.board_size

        # Use torch.jit.trace to compile the model to TorchScript for faster inference
        example_input = torch.randn(32, 2, 13, 13)
        self.model = torch.jit.trace(original_model, example_input)

        self.board = Board(size=self.board_size, switch_allowed=True)
        self.last_move = None

        # Internal copy of the board
        self.game = MCTSGame(self.board, self.config, self.model)
        

    def make_move(self, turn: int, board: Board, opp_move: Move | None) -> Move:
        if opp_move is not None:
            if opp_move == Move(-1, -1):
                self.board.set_stone(self.last_move)
            else:
                self.board.set_stone((opp_move.x, opp_move.y))

        move1d, switched = self.game.single_move()
        move = to_move(move1d, self.board_size)
        self.last_move = move

        if switched:
            return Move(-1, -1)

        return Move(*move)
            
