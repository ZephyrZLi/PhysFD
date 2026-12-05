from torch import nn
from torch import Tensor
from typing import Union, Callable


class Transpose(nn.Module):
    def __init__(self, *dims, contiguous=False):
        super().__init__()
        self.dims, self.contiguous = dims, contiguous

    def forward(self, x: Tensor) -> Tensor:
        return x.transpose(*self.dims).contiguous() if self.contiguous else x.transpose(*self.dims)


def get_activation_fn(activation: Union[str, Callable]) -> nn.Module:
    if callable(activation): return activation()
    elif activation.lower() == "relu":  return nn.ReLU()
    elif activation.lower() == "gelu":  return nn.GELU()
    raise ValueError(f'{activation} is not available. Use "relu", "gelu", or callable.')
