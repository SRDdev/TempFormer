import torch
import torch.nn as nn
import torch.nn.functional as F

class ConvLayer(nn.Module):
    def __init__(self, c_in):
        """
        Define: Convolutional Layer with batch normalization and ELU activation.
        Args:
            c_in (int): Input channels.
        """
        super(ConvLayer, self).__init__()
        padding = 1 if torch.__version__ >= '1.5.0' else 2
        self.downConv = nn.Conv1d(in_channels=c_in,
                                  out_channels=c_in,
                                  kernel_size=3,
                                  padding=padding,
                                  padding_mode='circular')
        self.norm = nn.BatchNorm1d(c_in)
        self.activation = nn.ELU()
        self.maxPool = nn.MaxPool1d(kernel_size=3, stride=2, padding=1)

    def forward(self, x):
        """
        Forward pass of the Convolutional Layer.
        Args:
            x (torch.Tensor): Input tensor.
        Returns:
            torch.Tensor: Output tensor after convolution, normalization, activation, and max pooling.
        """
        x = self.downConv(x.permute(0, 2, 1))
        x = self.norm(x)
        x = self.activation(x)
        x = self.maxPool(x)
        x = x.transpose(1, 2)
        return x

class EncoderLayer(nn.Module):
    def __init__(self, attention, d_model, d_ff=None, dropout=0.1, activation="relu"):
        """
        Define: Encoder Layer with attention mechanism, feedforward layer, and normalization.
        Args:
            attention (nn.Module): Attention mechanism.
            d_model (int): Dimension of the model.
            d_ff (int): Dimension of the feedforward layer. If None, it is set to 4*d_model.
            dropout (float): Dropout probability. Default is 0.1.
            activation (str): Activation function. "relu" or "gelu". Default is "relu".
        """
        super(EncoderLayer, self).__init__()
        d_ff = d_ff or 4 * d_model
        self.attention = attention
        self.conv1 = nn.Conv1d(in_channels=d_model, out_channels=d_ff, kernel_size=1)
        self.conv2 = nn.Conv1d(in_channels=d_ff, out_channels=d_model, kernel_size=1)
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)
        self.activation = F.relu if activation == "relu" else F.gelu

    def forward(self, x, attn_mask=None):
        """
        Forward pass of the Encoder Layer.
        Args:
            x (torch.Tensor): Input tensor.
            attn_mask (torch.Tensor): Mask for attention mechanism. Default is None.
        Returns:
            torch.Tensor: Output tensor after applying attention and feedforward mechanisms.
            torch.Tensor: Attention scores.
        """
        new_x, attn = self.attention(
            x, x, x,
            attn_mask=attn_mask
        )
        x = x + self.dropout(new_x)

        y = x = self.norm1(x)
        y = self.dropout(self.activation(self.conv1(y.transpose(-1, 1))))
        y = self.dropout(self.conv2(y).transpose(-1, 1))

        return self.norm2(x + y), attn

class Encoder(nn.Module):
    def __init__(self, attn_layers, conv_layers=None, norm_layer=None):
        """
        Define: Encoder composed of multiple Encoder Layers with optional Convolutional Layers.
        Args:
            attn_layers (list): List of Encoder Layer instances with attention mechanisms.
            conv_layers (list): List of Convolutional Layer instances. Default is None.
            norm_layer (nn.Module): Normalization layer. If None, no normalization is applied.
        """
        super(Encoder, self).__init__()
        self.attn_layers = nn.ModuleList(attn_layers)
        self.conv_layers = nn.ModuleList(conv_layers) if conv_layers is not None else None
        self.norm = norm_layer

    def forward(self, x, attn_mask=None):
        """
        Forward pass of the Encoder.
        Args:
            x (torch.Tensor): Input tensor.
            attn_mask (torch.Tensor): Mask for attention mechanism. Default is None.
        Returns:
            torch.Tensor: Output tensor after passing through all Encoder Layers and optional Convolutional Layers.
            list: List of attention scores for each Encoder Layer.
        """
        attns = []
        if self.conv_layers is not None:
            for attn_layer, conv_layer in zip(self.attn_layers, self.conv_layers):
                x, attn = attn_layer(x, attn_mask=attn_mask)
                x = conv_layer(x)
                attns.append(attn)
            x, attn = self.attn_layers[-1](x, attn_mask=attn_mask)
            attns.append(attn)
        else:
            for attn_layer in self.attn_layers:
                x, attn = attn_layer(x, attn_mask=attn_mask)
                attns.append(attn)

        if self.norm is not None:
            x = self.norm(x)

        return x, attns

class EncoderStack(nn.Module):
    def __init__(self, encoders, inp_lens):
        """
        Define: Stack of Encoders with different input lengths.
        Args:
            encoders (list): List of Encoder instances.
            inp_lens (list): List of input lengths corresponding to each Encoder.
        """
        super(EncoderStack, self).__init__()
        self.encoders = nn.ModuleList(encoders)
        self.inp_lens = inp_lens

    def forward(self, x, attn_mask=None):
        """
        Forward pass of the Encoder Stack.
        Args:
            x (torch.Tensor): Input tensor.
            attn_mask (torch.Tensor): Mask for attention mechanism. Default is None.
        Returns:
            torch.Tensor: Output tensor after passing through all Encoders.
            list: List of attention scores for each Encoder.
        """
        x_stack = []
        attns = []
        for i_len, encoder in zip(self.inp_lens, self.encoders):
            inp_len = x.shape[1] // (2**i_len)
            x_s, attn = encoder(x[:, -inp_len:, :])
            x_stack.append(x_s)
            attns.append(attn)
        x_stack = torch.cat(x_stack, -2)
        
        return x_stack, attns
