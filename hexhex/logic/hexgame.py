# Adapted from https://github.com/harbecke/HexHex

import torch
import torch.nn as nn

from hexhex.utils import utils


class MultiHexGame():
    def __init__(self, boards, models, temperature, temperature_decay, gamma=1):
        torch.set_num_threads(4)
        self.boards = boards
        self.board_size = self.boards[0].size
        self.batch_size = len(boards)
        self.models = [nn.DataParallel(model).to(utils.device) for model in models]
        self.temperature = temperature
        self.temperature_decay = temperature_decay
        self.gamma = gamma

    def __repr__(self):
        return ''.join([str(board) for board in self.boards])

    def play_moves(self):
        while True:
            for model in self.models:
                self.batched_single_move(model)
                if self.current_boards == []:
                    self.positions_tensor = self.positions_tensor.view(-1, 1)
                    targets = utils.get_targets(self.boards, self.gamma)
                    return self.output_boards_tensor, self.positions_tensor, targets

    def batched_single_move(self, model):        
        self.current_boards = []
        self.current_boards_tensor = torch.Tensor()
        
        for board_idx in range(self.batch_size):
            if self.boards[board_idx].winner == False:
                self.current_boards.append(board_idx)
                self.current_boards_tensor = torch.cat((self.current_boards_tensor, self.boards[board_idx].board_tensor.unsqueeze(0)))

        if self.current_boards == []:
            return
        
        self.current_boards_tensor = self.current_boards_tensor.to(utils.device)

        with torch.no_grad():
            outputs_tensor = model(self.current_boards_tensor)

        moves_count = len(self.boards[self.current_boards[0]].made_moves)
        positions1d = utils.tempered_moves_selection(outputs_tensor, self.temperature*self.temperature_decay**moves_count)

        for idx in range(len(self.current_boards)):
            correct_position = utils.correct_position1d(positions1d[idx].item(), self.board_size,
                self.boards[self.current_boards[idx]].player)
            switched, correct_position = self.boards[self.current_boards[idx]].set_stone(correct_position)
        return outputs_tensor, correct_position, switched
