import math
import torch
from torch import autograd as autograd
from torch import nn as nn
from torch.nn import functional as F

from basicsr.utils.registry import LOSS_REGISTRY

@LOSS_REGISTRY.register()
class SparsityLoss(nn.Module):
    '''
    Defines the sparsity loss, consisting of two parts:
    - network loss: MSE between computational budget used for whole network and target
    - block loss: sparsity (percentage of used FLOPS between 0 and 1) in a block must lie between upper and lower bound.
    This loss is annealed.
    '''

    def __init__(self,sparsity_target):
        super(SparsityLoss, self).__init__()
        self.sparsity_target = sparsity_target
    def forward(self, mask_loss):
        theta = 0.0001
        return theta*mask_loss