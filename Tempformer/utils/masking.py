#-----------Imports---------------#
import torch
#-----------Masks---------------#
class TriangularCausalMask():
    def __init__(self, B, L, device="cpu"):
        """
        TriangularCausalMask constructor to create a causal mask for self-attention mechanisms.

        Args:
        - B (int): Batch size.
        - L (int): Sequence length.
        - device (str): Device to store the mask tensor. Default is "cpu".
        """
        mask_shape = [B, 1, L, L]
        with torch.no_grad():
            self._mask = torch.triu(torch.ones(mask_shape, dtype=torch.bool), diagonal=1).to(device)

    @property
    def mask(self):
        """
        Get the causal mask tensor.

        Returns:
        - torch.Tensor: Causal mask tensor.
        """
        return self._mask

class ProbMask():
    def __init__(self, B, H, L, index, scores, device="cpu"):
        """
        ProbMask constructor to create a mask for masked self-attention probabilities.

        Args:
        - B (int): Batch size.
        - H (int): Number of attention heads.
        - L (int): Sequence length.
        - index (torch.Tensor): Indices indicating the selected positions.
        - scores (torch.Tensor): Attention scores.
        - device (str): Device to store the mask tensor. Default is "cpu".
        """
        _mask = torch.ones(L, scores.shape[-1], dtype=torch.bool).to(device).triu(1)
        _mask_ex = _mask[None, None, :].expand(B, H, L, scores.shape[-1])
        indicator = _mask_ex[torch.arange(B)[:, None, None],
                             torch.arange(H)[None, :, None],
                             index, :].to(device)
        self._mask = indicator.view(scores.shape).to(device)
    
    @property
    def mask(self):
        """
        Get the masked attention probability tensor.

        Returns:
        - torch.Tensor: Masked attention probability tensor.
        """
        return self._mask