"""Shape-independent fp32 projection arithmetic for CPU evaluation.

GEMM and GEMV may differ by one ulp. A subsequent IF rounding operation can turn
that into an entire spike, so ordinary allclose linear outputs are insufficient.
Batched single-row products use the same accumulation for each token regardless
of sequence/batch shape. expand() shares weights without allocating copies.
Training and non-CPU execution keep the original F.linear implementation.
"""
import torch
from torch import nn
from torch.nn import functional as F


def cpu_linear(x, weight, bias=None):
    flat = x.reshape(-1, x.shape[-1])
    if flat.shape[0] == 1 and bias is None:
        # The singleton bmm is the same single-row BLAS product. Avoid its
        # batched dispatch overhead for the common batch-one decode case.
        return F.linear(flat, weight).reshape(*x.shape[:-1], weight.shape[0])
    output = torch.bmm(flat.unsqueeze(1),
                       weight.t().unsqueeze(0).expand(flat.shape[0], -1, -1)).squeeze(1)
    if bias is not None:
        output = output + bias
    return output.reshape(*x.shape[:-1], weight.shape[0])


class CPUStableLinear(nn.Linear):
    def forward(self, x):
        if not self.training and x.device.type == 'cpu' and x.dtype == torch.float32:
            return cpu_linear(x, self.weight, self.bias)
        return F.linear(x, self.weight, self.bias)
