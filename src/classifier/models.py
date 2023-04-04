import torch
from torch import nn
import numpy as np
import pytorch_lightning as pl
from torchaudio.transforms import MFCC
from pathlib import Path
from typing import Union
from ..cpc.models import CPC_base_model
from .cpc_facebook import load_cpc_features
from .lm_baselines import LM_encoder


class MFCC_Encoder(nn.Module):
    def __init__(self, n_mfcc: int = 256, sr: int = 16000, avg_over_time: bool = True):
        """
        :param n_mfcc: Number of mfc coefficients to retain
        :param sr: sample rate
        :param n_fft: Number of bins in STFT
        :param avg_over_time: if True, then returns average over the 1st dim
        """
        super().__init__()
        melkwargs = {"n_mels": max(128, n_mfcc), "n_fft": 321}
        self.n_mfcc = n_mfcc
        self.MFCC = MFCC(n_mfcc=n_mfcc, melkwargs=melkwargs, sample_rate=sr)
        self.avg_over_time = avg_over_time

    def forward(self, x):
        """
        :param x: batched signal of shape [B, C, N]
            where
                B - batch size
                C - the number of channels (=1)
                N -  the length of a signal
        :return: torch.tensor representing features for the signal,
        of shape [B, # of windows, n_mfcc] if avg_over_time=False,
        or [B, # of windows, n_mfcc] if avg_over_time=True
        """
        x = x.view(x.size(0), -1)
        x = self.MFCC(x)
        if self.avg_over_time:
            return x.mean(dim=2)
        return x.transpose(1, 2)


class CPC_encoder(nn.Module):
    def __init__(
        self,
        cpc_model: nn.Module,
        emb_mode: str,
        normalize: bool = True,
        avg_over_time: bool = False,
    ):
        super().__init__()
        self.model = cpc_model
        self.emb_mode = emb_mode
        self.normalize = normalize
        self.avg_over_time = avg_over_time

    def forward(self, x):
        """
        :param x: batched signal of shape [B, C, N]
            where
                B - batch size
                C - the number of channels (=1)
                N -  the length of a signal
        :param emb_mode: the method for extracting features from CPC,
        can be:
            c_last: take last context RNN embedding (for the last timestamp)
            c: return all context RNN embeddings for all timestamps
            z: return all Encoder embeddings for all timestamps

        :param normalize: whether to perform L2-normalization to vectors
        :param avg_over_time: whether to average embeddings over time dimension
        :return: torch.tensor representing features for the signal,
        of shape
        for all cpc-*, except cpc-facebook:
        if avg_over_time = False:
            if emb_mode==c_last: [B, 256]
            if emb_mode==c: [B, N // 160, 256]
            if emb_mode==z: [B, N // 160, 512]
        else:
            if emb_mode==c_last: [B, 256]
            if emb_mode==c: [B, 256]
            if emb_mode==z: [B, 512]

        for cpc-facebook [B, N//160, 256] or [B, 256] correspondingly
        """
        z_emb, c_emb = self.model(x)

        if self.emb_mode == "c":
            emb = c_emb
        elif self.emb_mode == "z":
            emb = z_emb
        elif self.emb_mode == "c_last":
            emb = c_emb[:, -1, :]
        else:
            raise ValueError(f"Unknown embeddings mode: {self.emb_mode}")

        if self.avg_over_time and self.emb_mode in ["c", "z"]:
            emb = emb.mean(dim=1)
        if self.normalize:
            emb = torch.nn.functional.normalize(emb, dim=-1)

        return emb


class LinearClassifier(nn.Module):
    def __init__(self, in_dim: int, out_dim: int, num_layers: int):
        super().__init__()
        layers = [nn.Linear(in_dim, out_dim)]
        for i in range(num_layers - 1):
            layers.append(nn.ReLU())
            layers.append(nn.Dropout(0.3))
            layers.append(nn.Linear(out_dim, out_dim))

        self.model = nn.Sequential(*layers)

    def forward(self, x):
        return self.model(x)


# class PoolClassifier(nn.Module):
#     def __init__(self, in_dim: int, out_dim: int) -> None:
#         super().__init__()
#         # [B, N, emb_dim]
#         self.model = nn.Sequential(
#             nn.MaxPool2d((3, 3)),
#             nn.Linear(in_dim // 3, 4096),
#             nn.AdaptiveAvgPool2d((1, 4096)),
#             nn.Linear(4096, 1024),
#             nn.Linear(1024, out_dim)
#         )

#     def forward(self, x):
#         y = self.model(x)
#         return y


class ClassifierModel(pl.LightningModule):
    def __init__(
        self,
        feature_mode: str,
        task: str,
        in_dim: int = 256,
        out_dim: int = 41,
        class_lr: float = 2e-3,
        cpc_ckpt_path: Union[str, Path] = None,
        classifier_layers_num: int = 1,
        emb_mode: str = "c",
        avg_mode: str = "not_avg",
        normalize_cpc: bool = True,
        encoder="ResnetEncoder",
        rnn: str = "GRU",
        decoder: str = "Linear",
    ):
        super().__init__()
        """
        :param feature_mode: method of encoding the signal, one of {"mfcc", "cpc-random", "cpc-pretrained", "cpc-fully", "wav2vec2"}
        :param task: classification task - speaker or phone
        :param cpc_model: if not None, the CPC model that transforms signal for classification
        :param in_dim: input dim to Linear Classifier
        :param out_dim: output dim of Linear Classifier (number of classes)
        :param class_lr: learning rate fot optimizing parameters of the classification model
        :param cpc_ckpt_path: path to the checkpoint of CPC_base_model (if needed)
        :param classifier_layers_num: the number of linear layers in classifier
        :param emb_mode: one of [c, z, c_last] (only relevant for cpc modes)
        :param avg_mode: whether to average features over time dimension and how (in speaker classification task)
        available modes:
            + not_avg - not average, predict class for each window that has embedding
            + avg - average window embeddings for the whole sequence, one label for sequence
            + avg_pred - predict classes for windows, average predictions to obtain one label per class
        :param normalize_cpc: whether to perform L2-normalization to vectors (only to CPC vectors)
        """
        self.save_hyperparameters()
        avg_over_time = True if avg_mode == "avg" else False
        if feature_mode == "mfcc":
            self.encoder = MFCC_Encoder(avg_over_time=avg_over_time)
        elif feature_mode == "cpc-random":
            cpc_model = CPC_base_model(encoder=encoder, rnn=rnn, decoder=decoder).model
            self.encoder = CPC_encoder(
                cpc_model, emb_mode, normalize_cpc, avg_over_time
            )
            self.encoder.eval()
            self.encoder.requires_grad_(False)
        elif feature_mode == "cpc-pretrained":
            cpc_model = (
                CPC_base_model(encoder=encoder, rnn=rnn, decoder=decoder)
                .load_from_checkpoint(cpc_ckpt_path)
                .model
            )
            self.encoder = CPC_encoder(
                cpc_model, emb_mode, normalize_cpc, avg_over_time
            )
            self.encoder.eval()
            self.encoder.requires_grad_(False)
        elif feature_mode == "cpc-fully":
            cpc_model = CPC_base_model(encoder=encoder, rnn=rnn, decoder=decoder).model
            self.encoder = CPC_encoder(
                cpc_model, emb_mode, normalize_cpc, avg_over_time
            )
            self.encoder.train()
            self.encoder.requires_grad_(True)
        elif feature_mode == "cpc-facebook":
            cpc_model = load_cpc_features(torch.load(cpc_ckpt_path))
            # normalization inside cpc model
            self.encoder = CPC_encoder(
                cpc_model,
                emb_mode=emb_mode,
                normalize=False,
                avg_over_time=avg_over_time,
            )
            self.encoder.eval()
            self.encoder.requires_grad_(False)
        elif feature_mode == "wav2vec2" or feature_mode == "hubert":
            self.encoder = LM_encoder(
                avg_over_time=avg_over_time, model=feature_mode, emb_mode=emb_mode
            )
            self.encoder.eval()
            self.encoder.requires_grad_(False)

        self.feature_mode = feature_mode
        self.emb_mode = emb_mode
        self.avg_mode = avg_mode

        self.classifier = LinearClassifier(in_dim, out_dim, classifier_layers_num)
        # self.classifier = PoolClassifier(in_dim, out_dim)
        self.task = task
        self.class_lr = class_lr
        self.emb_mode = emb_mode
        self.out_dim = out_dim

    def forward(self, x):
        emb = self.encoder(x)
        preds = self.classifier(emb)
        return preds

    def run_step(self, batch: torch.tensor, batch_nb: int) -> dict[str, torch.tensor]:
        """
        step
        :param batch: batched audio data
        :param batch_nb: index of current batch
        :return: dict with loss and predictions for the current batch
        """
        loss_f = nn.CrossEntropyLoss()
        if self.task == "speaker":
            if self.avg_mode == "avg":
                # one embedding for the whole sequence
                x, y = batch
                res = self(x)
                res = res.view(res.shape[0], res.shape[-1])
                label_preds = torch.argmax(res, dim=1)
                loss_f = nn.CrossEntropyLoss()
                loss = loss_f(res, y)

                return {
                    "loss": loss,
                    "TP": torch.sum(label_preds == y),
                    "all_count": y.shape[0],
                }
            elif self.avg_mode == "not_avg":
                # separate embeddings for all timestamps in the sequence
                x, y = batch

                preds = self(x)
                y = (
                    y.reshape(x.shape[0], 1)
                    .expand(preds.shape[0], preds.shape[1])
                    .flatten()
                )

                preds = preds.view(-1, self.out_dim)
                label_preds = torch.argmax(preds, dim=1)
                loss = loss_f(preds, y)
                return {
                    "loss": loss,
                    "TP": torch.sum(label_preds == y),
                    "all_count": y.shape[0],
                }
            else:
                x, y = batch
                preds = self(x)  # [B, N, out_dim]
                y_flatten = (
                    y.reshape(x.shape[0], 1)
                    .expand(preds.shape[0], preds.shape[1])
                    .flatten()
                )

                loss = loss_f(preds.view(-1, self.out_dim), y_flatten)

                window_preds = torch.argmax(preds, dim=-1)  # [B, N]

                def bincount2d(arr, bins=None):
                    if bins is None:
                        bins = np.max(arr) + 1
                    count = np.zeros(shape=[len(arr), bins], dtype=np.int64)
                    indexing = (np.ones_like(arr).T * np.arange(len(arr))).T
                    np.add.at(count, (indexing, arr), 1)
                    return count

                seq_preds = np.argmax(bincount2d(window_preds.cpu().numpy()), axis=-1)
                return {
                    "loss": loss,
                    "TP": np.sum(seq_preds == y.cpu().numpy()),
                    "all_count": y.shape[0],
                }

        # phoneme task
        else:
            # separate embeddings for all timestamps in the sequence
            # mask for identifying padding
            x, y, mask = batch
            preds = self(x).view(-1, self.out_dim)
            label_preds = torch.argmax(preds, dim=1)
            y = y.flatten()
            mask = mask.flatten()
            loss = loss_f(preds[mask], y[mask])
            return {
                "loss": loss,
                "TP": torch.sum(label_preds == y),
                "all_count": y.shape[0],
            }

    def training_step(
        self, batch: torch.tensor, batch_nb: int
    ) -> dict[str, torch.tensor]:
        """
        Training step
        :param batch: batched audio data
        :param batch_nb: index of current batch
        :return: dict with train loss and predictions for the current batch
        """
        output = self.run_step(batch, batch_nb)
        return {
            "loss": output["loss"],
            "train_tp": output["TP"],
            "train_all": output["all_count"],
        }

    def training_epoch_end(self, outputs: list):
        """
        Epoch evaluation on train
        :param outputs: list with the data from training steps
        """
        avg_loss = torch.stack([x["loss"] for x in outputs]).mean()
        all_tp = [x["train_tp"] for x in outputs]
        all_count = [x["train_all"] for x in outputs]
        acc = sum(all_tp) / sum(all_count)

        print(
            f"Epoch {self.trainer.current_epoch}, Train_loss: {round(float(avg_loss), 3)}, Train_acc: {round(float(acc), 3)}"
        )
        self.log("train_loss", avg_loss, prog_bar=True, on_epoch=True, on_step=False)
        self.log("train_acc", acc, prog_bar=True, on_epoch=True, on_step=False)

    def validation_step(
        self, batch: torch.tensor, batch_nb: int
    ) -> dict[str, torch.tensor]:
        """
         Validation step
        :param batch: batched audio data
        :param batch_nb: index of current batch
        :return: dict with val loss and predictions for the current batch
        """
        output = self.run_step(batch, batch_nb)
        return {
            "val_loss": output["loss"],
            "val_tp": output["TP"],
            "val_all": output["all_count"],
        }

    def validation_epoch_end(self, outputs: list):
        """
        Epoch evaluation on val
        :param outputs: list with the data from validation steps
        """
        avg_loss = torch.stack([x["val_loss"] for x in outputs]).mean()
        all_tp = [x["val_tp"] for x in outputs]
        all_count = [x["val_all"] for x in outputs]
        acc = sum(all_tp) / sum(all_count)
        print(
            f"Epoch {self.trainer.current_epoch}, Val_loss: {round(float(avg_loss), 3)}, Val_acc: {round(float(acc), 3)}"
        )
        self.log("val_loss", avg_loss, prog_bar=True, on_epoch=True, on_step=False)
        self.log("val_acc", acc, prog_bar=True, on_epoch=True, on_step=False)

    def configure_optimizers(self):
        """Define optimizers and LR schedulers."""
        if self.feature_mode == "cpc-fully":
            params = [
                {"params": self.encoder.parameters(), "lr": 2e-4},
                {"params": self.classifier.parameters(), "lr": self.class_lr},
            ]
        else:
            params = [{"params": self.classifier.parameters(), "lr": self.class_lr}]

        optimizer = torch.optim.Adam(params, weight_decay=5e-4)

        lr_scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, mode="min", factor=0.1, patience=3, verbose=True
        )
        lr_dict = {
            "scheduler": lr_scheduler,
            "interval": "epoch",
            "frequency": 1,
            "monitor": "val_loss",
        }

        return [optimizer], [lr_dict]

    def test_step(self, batch: torch.tensor, batch_nb: int) -> dict[str, torch.tensor]:
        """
         Test step
        :param batch: batched audio data
        :param batch_nb: index of current batch
        :return: dict with test loss and predictions for the current batch
        """
        output = self.run_step(batch, batch_nb)
        return {
            "test_loss": output["loss"],
            "test_tp": output["TP"],
            "test_all": output["all_count"],
        }

    def test_epoch_end(self, outputs: list):
        """
        Epoch evaluation on test
        :param outputs: list with the data from test steps
        """
        avg_loss = torch.stack([x["test_loss"] for x in outputs]).mean()
        all_tp = [x["test_tp"] for x in outputs]
        all_count = [x["test_all"] for x in outputs]
        acc = sum(all_tp) / sum(all_count)
        print(
            f"Epoch {self.trainer.current_epoch}, Test_loss: {round(float(avg_loss), 3)}, Test_acc: {round(float(acc), 3)}"
        )
        self.log("test_loss", avg_loss, prog_bar=True, on_epoch=True, on_step=False)
        self.log("test_acc", acc, prog_bar=True, on_epoch=True, on_step=False)
