'''Helper functions for quantization'''

import torch
from evaluate import Evaluator 

### Uniform Quantization ### 

def clamp(params_q: torch.Tensor, lower_bound: int, upper_bound: int) -> torch.Tensor:
    '''Clamp the quantized parameters to the lower and upper bounds'''
    return torch.clamp(params_q, lower_bound, upper_bound)

def asymmetric_quantization(params: torch.Tensor, bits: int) -> tuple[torch.Tensor, float, int]:
    '''Asymmetric quantization of the parameters'''
    
    # calculate the scale and zero point
    alpha = torch.max(params)
    beta = torch.min(params)
    scale = (alpha - beta) / (2**bits - 1)
    zero = -1 * torch.round(beta / scale)
    
    lower_bound = 0
    upper_bound = 2**bits - 1
    
    # quantize the parameters
    params_q = clamp(torch.round(params / scale + zero), lower_bound, upper_bound)
    
    return params_q, scale, zero

def asymmetric_dequantization(params_q: torch.Tensor, scale: float, zero: int) -> torch.Tensor:
    '''Dequantize the parameters'''
    return (params_q - zero) * scale

def symmetric_quantization(params: torch.Tensor, bits: int) -> tuple[torch.Tensor, float]:
    '''Symmetric quantization of the parameters'''
    
    alpha = torch.max(torch.abs(params))
    scale = alpha / (2**(bits-1) - 1)
    
    lower_bound = -2**(bits-1)
    upper_bound = 2**(bits-1) - 1
    
    params_q = clamp(torch.round(params / scale), lower_bound, upper_bound)
    
    return params_q, scale

def symmetric_dequantization(params_q: torch.Tensor, scale: float) -> torch.Tensor:
    '''Dequantize the parameters'''
    return params_q * scale

def quantization_error(params: torch.Tensor, params_q: torch.Tensor) -> float:
    '''Calculate the quantization error'''
    return torch.mean((params - params_q)**2)

class ResidualCoding(Evaluator):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)

    def compute_residual(self):
        pass 
