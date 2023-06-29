import torch
from torch import nn
from math import log

#### Encoder CNN network

class ConvLayerNormBlock(nn.Module):
    def __init__(self, 
                 c_in: int,
                 c_out: int,
                 kernel_size: int, 
                 stride: int,
                 padding: int
                 ) -> None:
        super().__init__()
        self.conv =  nn.Conv1d(c_in, c_out, kernel_size=kernel_size, stride=stride, padding=padding)
        self.layer_norm = nn.LayerNorm(c_out)
        self.activation = nn.GELU()

    def forward(self, x):
        x = self.conv(x)
        x = x.transpose(-1, -2)
        x = self.layer_norm(x)
        x = x.transpose(-1, -2)
        x = self.activation(x)
        return x
        

class CPCEncoderLayerNorm(nn.Module):
    """
    CPCResnetEncoderBig with waveform normalization and Layernorm like in wav2vec2.0
    """
    def __init__(self, 
                 hidden_dim: int = 512,
                 extra_conv_n: int = 1):
        super().__init__()

        self.model = nn.Sequential(
            ConvLayerNormBlock(1, hidden_dim, 10, 5, 3),
            ConvLayerNormBlock(hidden_dim, hidden_dim, 8, 4, 3),
            ConvLayerNormBlock(hidden_dim, hidden_dim, 4, 2, 1),
            ConvLayerNormBlock(hidden_dim, hidden_dim, 4, 2, 1),
            ConvLayerNormBlock(hidden_dim, hidden_dim, 4, 2, 1)
        )

    def forward(self, x: torch.tensor) -> torch.tensor:
        """
        :param x: torch.tensor of shape [B, 1, N],
        where
            B - batch size
            N - the signal length
        (second dimension stands for the number of channels, which is 1 for our speech data)
        :return: torch.tensor of shape [B, hidden_dim, N // 160]
        """
        # waveform normalization
        m = torch.mean(x, dim=-1, keepdim=True)
        var = torch.var(x, dim=-1, keepdim=True)
        x_norm = (x - m) / torch.sqrt(var + 1e-7)
        # extracting encoder vectors
        return self.model(x_norm)
    

class CPCEncoderLayerNormBig(nn.Module):
    """
    CPCResnetEncoderBig with waveform normalization and Layernorm like in wav2vec2.0
    """
    def __init__(self, 
                 hidden_dim: int = 512,
                 extra_conv_n: int = 1):
        super().__init__()

        self.model = nn.Sequential(
            ConvLayerNormBlock(1, hidden_dim, 10, 5, 3),
            ConvLayerNormBlock(hidden_dim, hidden_dim, 8, 4, 3),
            ConvLayerNormBlock(hidden_dim, hidden_dim, 4, 2, 1),
            ConvLayerNormBlock(hidden_dim, hidden_dim, 4, 2, 1),
            ConvLayerNormBlock(hidden_dim, hidden_dim, 4, 2, 1),
            ConvLayerNormBlock(hidden_dim, hidden_dim, 3, 1, 1),
            ConvLayerNormBlock(hidden_dim, hidden_dim, 3, 1, 1),
            ConvLayerNormBlock(hidden_dim, hidden_dim, 3, 1, 1),
            ConvLayerNormBlock(hidden_dim, hidden_dim, 3, 1, 1)
        )

    def forward(self, x: torch.tensor) -> torch.tensor:
        """
        :param x: torch.tensor of shape [B, 1, N],
        where
            B - batch size
            N - the signal length
        (second dimension stands for the number of channels, which is 1 for our speech data)
        :return: torch.tensor of shape [B, hidden_dim, N // 160]
        """
        # waveform normalization
        m = torch.mean(x, dim=-1, keepdim=True)
        var = torch.var(x, dim=-1, keepdim=True)
        x_norm = (x - m) / torch.sqrt(var + 1e-7)
        # extracting encoder vectors
        return self.model(x_norm)


### Transformer Context Network

class PositionEmbedding(nn.Module):
    def __init__(self, seq_len, dmodel, dropout=0.1):
        """
        :param seq_len: sequence length
        :param dmodel: dimensionality of the model 
        :param dropout: probability of dropout
        """
        super().__init__()
        pos = torch.arange(0., seq_len).unsqueeze(1).repeat(1, dmodel)
        dim = torch.arange(0., dmodel).unsqueeze(0).repeat(seq_len, 1)
        div = torch.exp(- log(10000) * (2*(dim//2)/dmodel))
        pos *= div
        pos[:, 0::2] = torch.sin(pos[:, 0::2])
        pos[:, 1::2] = torch.cos(pos[:, 1::2])
        self.register_buffer('pe', pos.unsqueeze(0))
        self.dropout = nn.Dropout(p=dropout)

    def forward(self, x):
        x += self.pe[:, :x.size(1), :]
        return self.dropout(x)
    
class TransformerFeatureProjection(nn.Module):
    def __init__(self, 
                 in_dim: int,
                 out_dim: int,
                 p_drop: int = 0.1
                 ):
        super().__init__()
        self.layer_norm = nn.LayerNorm(in_dim)
        self.projection = nn.Linear(in_dim, out_dim)
        self.dropout = nn.Dropout(p_drop)

    def forward(self, hidden_states):
        hidden_states = self.layer_norm(hidden_states)
        hidden_states = self.projection(hidden_states)
        hidden_states = self.dropout(hidden_states)
        return hidden_states


class TransformerPredictionNetwork(nn.Module):
    def __init__(self, 
                 k: int,
                 in_dim: int,
                 out_dim: int,
                 p_drop: int = 0.1
                 ):
        super().__init__()
                
        self.k = k

        self.Ws = nn.ModuleList([nn.Sequential(nn.Linear(in_dim, out_dim), 
                                               nn.LayerNorm(out_dim),
                                               nn.GELU(),
                                               nn.Dropout(p_drop)) for _ in range(self.k)])

    def forward(self, x):
        z_predictions = []
        for i in range(self.k):
            z_pred = self.Ws[i](x)
            z_predictions.append(z_pred)
        return torch.stack(z_predictions, dim=2)


class TransformerContextNetwork(nn.Module):
    def __init__(self,
                 input_size: int,
                 hidden_size: int,
                 batch_first: bool = True,
                 seq_len: int = 128,
                 num_layers: int = 12,
                 p_drop: float = 0.1) -> None:
        super().__init__()
        encoder_layer = nn.TransformerEncoderLayer(d_model=hidden_size, 
                                                   batch_first=batch_first,
                                                   nhead=8)
        self.model = nn.TransformerEncoder(encoder_layer=encoder_layer, 
                                           num_layers=num_layers, 
                                           norm=nn.LayerNorm(hidden_size))
        # positional embeddings like in original Transformer
        self.pos_emb = PositionEmbedding(seq_len=seq_len, dmodel=hidden_size)
        self.layer_norm = nn.LayerNorm(hidden_size)
        self.dropout = nn.Dropout(p_drop)

        # self.feature_projection = TransformerFeatureProjection(input_size, hidden_size)

    def forward(self, x, return_hidden_states=False):
        """
        :param x: hidden_states of shape [B, N, C] (8, 128, 512)
        """
        # # changing dimensionality of hidden states
        # x = self.feature_projection(x)
        # is_causal
        position_emb = self.pos_emb(x)
        x = x + position_emb
        x = self.layer_norm(x)
        x = self.dropout(x)

        if not return_hidden_states:
            res = self.model(x, is_causal=True) 
            return res, None

         # for further inference (pooling embedding from 12 layers)
        hidden_states = []
        for layer in self.model.layers:
            x = layer(x, is_causal=True)
            hidden_states.append(x)
        return hidden_states, None


class TransformerContextNetworkStable(nn.Module):
    def __init__(self,
                 input_size: int,
                 hidden_size: int,
                 batch_first: bool = True,
                 seq_len: int = 128,
                 num_layers: int = 12,
                 p_drop: float = 0.1) -> None:
        super().__init__()
        encoder_layer = nn.TransformerEncoderLayer(d_model=hidden_size, 
                                                   batch_first=batch_first,
                                                   nhead=8,
                                                   norm_first=True,
                                                   activation='gelu') # like in wav2vec2stablenormencoder
        self.model = nn.TransformerEncoder(encoder_layer=encoder_layer, 
                                           num_layers=num_layers, 
                                           norm=nn.LayerNorm(hidden_size))
        # positional embeddings like in original Transformer
        self.pos_emb = PositionEmbedding(seq_len=seq_len, dmodel=hidden_size)
        self.dropout = nn.Dropout(p_drop)

        self.feature_projection = TransformerFeatureProjection(input_size, hidden_size)

    def forward(self, 
                x,
                return_hidden_states=False):
        """
        :param x: hidden_states of shape [B, N, C] (8, 128, 512)
        """
        # changing dimensionality of hidden states
        x = self.feature_projection(x)
        # adding positional embeddings
        position_emb = self.pos_emb(x)
        x = x + position_emb
        x = self.dropout(x)

        if not return_hidden_states:
            res = self.model(x, is_causal=True) 
            return res, None
        # for further inference (pooling embedding from 12 layers)
        hidden_states = []
        for layer in self.model.layers:
            x = layer(x, is_causal=True)
            hidden_states.append(x)
        hidden_states[-1] = self.model.norm(hidden_states[-1])
        return hidden_states, None