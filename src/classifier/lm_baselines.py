# TODO: encoder wav2vec 2.0 с таким же интерфейсом как у меня в классификации
from torch import nn
import torch
from transformers import (
    Wav2Vec2FeatureExtractor,
    Wav2Vec2Model,
    HubertModel,
    AutoFeatureExtractor,
)


class LM_encoder(nn.Module):
    def __init__(self, avg_over_time: bool = False, model="wav2vec2", emb_mode="c"):
        """
        Extracts features from Large models
        :param avg_over_time: whether to average embeddings over time dimension
        :param model: model to use, one of {wav2vec2, hubert}
        :param emb_mode: how to extract features from the model
            + c or z - just extracting the last hidden state
            + c_last - taking the last embedding of last hidden state
        """
        super().__init__()
        if model == "wav2vec2":
            self.processor = Wav2Vec2FeatureExtractor.from_pretrained(
                "facebook/wav2vec2-base-960h"
            )
            self.model = Wav2Vec2Model.from_pretrained("facebook/wav2vec2-base")
        elif model == "hubert":
            self.processor = AutoFeatureExtractor.from_pretrained(
                "facebook/hubert-base-ls960"
            )
            self.model = HubertModel.from_pretrained("facebook/hubert-base-ls960")
        self.avg_over_time = avg_over_time
        self.emb_mode = emb_mode

    def forward(self, x: torch.tensor):
        """
        :param x: batched signal of shape [B, C, N]
            where
                B - batch size
                C - the number of channels (=1)
                N -  the length of a signal

        :return: torch.tensor representing features for the signal,
        of shape
        if avg_over_time = False:
            [B, N // 400 (???), 768]
        else:
            [B, 768]
        """
        B, _, N = x.shape
        x = x.view(B, N)
        x = (x - x.mean(dim=-1, keepdim=True)) / torch.sqrt(
            x.var(dim=-1, keepdim=True) + 1e-7
        )
        with torch.no_grad():
            emb = self.model(x).last_hidden_state
        if self.avg_over_time and self.emb_mode != "c_last":
            emb = emb.mean(dim=1)
        elif self.emb_mode == "c_last":
            emb = emb[:, -1, :]
        return emb
