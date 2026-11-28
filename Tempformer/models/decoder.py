#----------Imports------------#
import torch
import torch.nn as nn
import torch.nn.functional as F
#----------Decoder Layer------------#
class DecoderLayer(nn.Module):
    def __init__(self, self_attention, cross_attention, d_model, d_ff=None,
                 dropout=0.1, activation="relu"):
        """
        Define: Decoder Layer with self-attention and cross-attention mechanisms.
        Args:
            self_attention (nn.Module): Self-attention mechanism.
            cross_attention (nn.Module): Cross-attention mechanism.
            d_model (int): Dimension of the model.
            d_ff (int): Dimension of the feedforward layer. If None, it is set to 4*d_model.
            dropout (float): Dropout probability. Default is 0.1.
            activation (str): Activation function. "relu" or "gelu". Default is "relu".
        """
        super(DecoderLayer, self).__init__()
        d_ff = d_ff or 4*d_model
        self.self_attention = self_attention
        self.cross_attention = cross_attention
        self.conv1 = nn.Conv1d(in_channels=d_model, out_channels=d_ff, kernel_size=1)
        self.conv2 = nn.Conv1d(in_channels=d_ff, out_channels=d_model, kernel_size=1)
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.norm3 = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)
        self.activation = F.relu if activation == "relu" else F.gelu

    def forward(self, x, cross, x_mask=None, cross_mask=None):
        """
        Forward pass of the Decoder Layer.
        Args:
            x (torch.Tensor): Input tensor for self-attention.
            cross (torch.Tensor): Input tensor for cross-attention.
            x_mask (torch.Tensor): Mask for self-attention.
            cross_mask (torch.Tensor): Mask for cross-attention.
        Returns:
            torch.Tensor: Output tensor after applying self-attention and cross-attention mechanisms.
        """
        x = x + self.dropout(self.self_attention(
            x, x, x,
            attn_mask=x_mask
        )[0])
        x = self.norm1(x)

        x = x + self.dropout(self.cross_attention(
            x, cross, cross,
            attn_mask=cross_mask
        )[0])

        y = x = self.norm2(x)
        y = self.dropout(self.activation(self.conv1(y.transpose(-1,1))))
        y = self.dropout(self.conv2(y).transpose(-1,1))

        return self.norm3(x+y)
#----------Decoder------------#
class Decoder(nn.Module):
    def __init__(self, layers, norm_layer=None):
        """
        Define: Decoder composed of multiple Decoder Layers.
        Args:
            layers (list): List of Decoder Layer instances.
            norm_layer (nn.Module): Normalization layer. If None, no normalization is applied.
        """
        super(Decoder, self).__init__()
        self.layers = nn.ModuleList(layers)
        self.norm = norm_layer

    def forward(self, x, cross, x_mask=None, cross_mask=None):
        """
        Forward pass of the Decoder.
        Args:
            x (torch.Tensor): Input tensor for self-attention.
            cross (torch.Tensor): Input tensor for cross-attention.
            x_mask (torch.Tensor): Mask for self-attention.
            cross_mask (torch.Tensor): Mask for cross-attention.
        Returns:
            torch.Tensor: Output tensor after passing through all Decoder Layers.
        """
        for layer in self.layers:
            x = layer(x, cross, x_mask=x_mask, cross_mask=cross_mask)

        if self.norm is not None:
            x = self.norm(x)

        return x
