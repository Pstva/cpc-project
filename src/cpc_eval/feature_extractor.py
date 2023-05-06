import torch
from torch import nn
from torchaudio.transforms import MFCC
from torchaudio import pipelines

"""
All encoders get input [B, C, N] and return [B, c // downsample rate, emb_dim]
"""


class CPC_feature_extractor(nn.Module):
    def __init__(self, 
                 cpc_model: nn.Module,
                 emb_mode: str,
                 normalize: bool = True,
                 ) -> None:
        super().__init__()
        self.model = cpc_model
        self.emb_mode = emb_mode
        self.normalize = normalize

    def forward(self, x: torch.tensor) -> torch.tensor:
        """
        :param x: batched signal of shape [B, C, N]
            where
                B - batch size
                C - the number of channels (=1)
                N -  the length of a signal
        :param emb_mode: the method for extracting features from CPC,
        can be:
            c: return all context RNN embeddings for all timestamps
            z: return all Encoder embeddings for all timestamps

        :param normalize: whether to perform L2-normalization to embeddings 

        :return: torch.tensor representing features for the signal,
        of shape
        for all cpc-*, except cpc-facebook:
            if emb_mode==c: [B, N // 160, 256]
            if emb_mode==z: [B, N // 160, 512]
        for cpc-facebook: [B, N//160, 256]
        """
        z_emb, c_emb = self.model(x)

        if self.emb_mode == "c":
            emb = c_emb
        elif self.emb_mode == "z":
            emb = z_emb
        else:
            raise ValueError(f"Unknown embeddings mode: {self.emb_mode}")
        
        if self.normalize:
            emb = torch.nn.functional.normalize(emb, dim=-1)

        return emb


# class MFCC_feature_extractor(nn.Module):
#     def __init__(self, n_mfcc: int = 256, sr: int = 16000) -> None:
#         super().__init__()
#         self.MFCC = MFCC(n_mfcc=n_mfcc, melkwargs={"n_mels": max(128, n_mfcc), "n_fft": 321}, sample_rate=sr)

#     def forward(self, x: torch.tensor) -> torch.tensor:
#         """
#         :param x: batched signal of shape [B, C, N]
#             where
#                 B - batch size
#                 C - the number of channels (=1)
#                 N -  the length of a signal
#         :return: torch.tensor representing features for the signal,
#         of shape [B, # of windows, n_mfcc]
#         """
#         x = x.view(x.size(0), -1)
#         x = self.MFCC(x)
#         return x.transpose(1, 2)


class MFCC_feature_extractor(nn.Module):
    def __init__(self, n_mfcc: int = 256, sr: int = 16000) -> None:
        super().__init__()
        self.MFCC = MFCC(n_mfcc=n_mfcc, melkwargs={"n_mels": max(128, n_mfcc), "win_length": 160, "hop_length": 160}, sample_rate=sr)

    def forward(self, x: torch.tensor) -> torch.tensor:
        """
        :param x: batched signal of shape [B, C, N]
            where
                B - batch size
                C - the number of channels (=1)
                N -  the length of a signal
        :return: torch.tensor representing features for the signal,
        of shape [B, # of windows, n_mfcc]
        """
        x = x.view(x.size(0), -1)
        x = self.MFCC(x)
        return x.transpose(1, 2)


class WeightedAvg(nn.Module):
    def __init__(self, num_weights: int) -> None:
        """
        Layer with trainable weights for summing tensors
        Necessary for averaging hidden states from wav2vec2/hubert model

        :param num_weights: number of weights to train
        """
        super().__init__()
        # init weights for summing hidden states from the model
        # initially they are all equal, which is the same as just averaging
        self.states_weight = torch.nn.ParameterList([nn.Parameter(torch.tensor(1 / num_weights)) for _ in range(num_weights)])

    def forward(self, features: list[torch.tensor]) -> torch.tensor:
        """
        :param features: list with tensors that we need to sum with weights

        return tensor = sum over features with trainable weights
        """
        B, C, N = features[0].shape
        weighted_feature = torch.zeros(size=(B, C, N)).to(self.states_weight[0].device)
        for i, layer_emb in enumerate(features): #ith layer_emb [B, C, N] for ith layer
            weighted_feature += layer_emb * self.states_weight[i]
        return weighted_feature


class LM_feature_extractor(nn.Module):
    def __init__(self, model="wav2vec2") -> None:
        """
        Extracts features from Large models
        :param model: model to use, one of {wav2vec2, hubert}
        :param normalize_audio: whether to standardize audio before processing
        """
        super().__init__()
        if model == "wav2vec2":
            self.model = pipelines.WAV2VEC2_BASE.get_model()
        elif model == "hubert":
            self.model = pipelines.HUBERT_BASE.get_model()
        self.num_layers = 12

        self.pool_emb = WeightedAvg(self.num_layers)

    def forward(self, x) -> torch.tensor:
        """
        :param x: batched signal of shape [B, C, N]
            where
                B - batch size
                C - the number of channels (=1)
                N -  the length of a signal

        :return: torch.tensor representing features for the signal,
        of shape [B, N // 400 (???), 768]
        """
        B, _, N = x.shape
        x = x.view(B, N)
        with torch.no_grad():
            features, _ = self.model.extract_features(x, lengths=None, num_layers=None) # [B, C, N]
        emb = self.pool_emb(features) # [12, B, C, N]-> [B, C, N]
        return emb
