import torch
from torch import nn
import pytorch_lightning as pl
from torchmetrics import Accuracy
from torchaudio.transforms import MFCC
from pathlib import Path
from typing import Union
from ..cpc.models import CPC_base_model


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
    def __init__(self, cpc_model: nn.Module, emb_mode: str, normalize: int = True):
        super().__init__()
        self.model = cpc_model
        self.emb_mode = emb_mode
        self.normalize = normalize

    def forward(self, x):
        """
        :param x: batched signal of shape [B, C, N]
            where
                B - batch size
                C - the number of channels (=1)
                N -  the length of a signal
        :param emb_mode: the method for extracting features from CPC,
        can be:
            c_mean: average context RNN embeddings for all timestamps
            c_last: take last context RNN embedding (for the last timestamp)
            z_mean: average Encoder embeddings for all timestamps
            c: return all context RNN embeddings for all timestamps
            z: return all Encoder embeddings for all timestamps

        :param normalize: whether to perform L2-normalization to vectors
        :return: torch.tensor representing features for the signal,
        of shape
            if emb_mode==c_mean: [B, 256]
            if emb_mode==c_last: [B, 256]
            if emb_mode==z_mean: [B, 512]
            if emb_mode==c: [B, N // 160, 256]
            if emb_mode==z: [B, N // 160, 512]
        """
        z_emb, c_emb = self.model(x)

        if self.emb_mode == "c_mean":
            emb = c_emb.mean(dim=1)
        elif self.emb_mode == "c_last":
            emb = c_emb[:, -1, :]
        elif self.emb_mode == "z_mean":
            emb = z_emb.mean(dim=1)
        elif self.emb_mode == "c":
            emb = c_emb
        elif self.emb_mode == "z":
            emb = z_emb
        else:
            raise ValueError(f"Unknown embeddings mode: {self.emb_mode}")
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
        emb_mode: str = "c_mean",
        normalize_cpc: bool = True,
    ):
        super().__init__()
        """
        :param feature_mode: method of encoding the signal, one of {"mfcc", "cpc-random", "cpc-pretrained", "cpc-fully"}
        :param task: classification task - speaker or phone
        :param cpc_model: if not None, the CPC model that transforms signal for classification
        :param in_dim: input dim to Linear Classifier
        :param out_dim: output dim of Linear Classifier (number of classes)
        :param class_lr: learning rate fot optimizing parameters of the classification model
        :param cpc_ckpt_path: path to the checkpoint of CPC_base_model (if needed)
        :param classifier_layers_num: the number of linear layers in classifier
        :param emb_mode: one of [c_mean, z_mean, c_last] for speaker classification and [c, z] for phone
            (only relevant for cpc modes)
        :param normalize_cpc: whether to perform L2-normalization to vectors (only to CPC vectors)
        """
        if feature_mode == "mfcc":
            self.encoder = MFCC_Encoder(
                avg_over_time=(True if task == "speaker" else False)
            )
        elif feature_mode == "cpc-random":
            cpc_model = CPC_base_model().model
            self.encoder = CPC_encoder(cpc_model, emb_mode, normalize_cpc)
            self.encoder.eval()
            self.encoder.requires_grad_(False)
        elif feature_mode == "cpc-pretrained":
            cpc_model = CPC_base_model.load_from_checkpoint(cpc_ckpt_path).model
            self.encoder = CPC_encoder(cpc_model, emb_mode, normalize_cpc)
            self.encoder.eval()
            self.encoder.requires_grad_(False)
        elif feature_mode == "cpc-fully":
            cpc_model = CPC_base_model().model
            self.encoder = CPC_encoder(cpc_model, emb_mode, normalize_cpc)
            self.encoder.train()
            self.encoder.requires_grad_(True)
        self.feature_mode = feature_mode

        self.emb_mode = emb_mode

        self.classifier = LinearClassifier(in_dim, out_dim, classifier_layers_num)
        self.task = task
        self.class_lr = class_lr
        self.emb_mode = emb_mode

        self.acc_f = Accuracy(num_classes=out_dim, task="multiclass").to(self.device)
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
            x, y = batch
            res = self(x)
            loss_f = nn.CrossEntropyLoss()
            loss = loss_f(res, y)
            return {"loss": loss, "preds": res.detach(), "true": y}
        else:
            x, y, mask = batch
            preds = self(x).view(-1, self.out_dim)
            y = y.flatten()
            mask = mask.flatten()
            loss = loss_f(preds[mask], y[mask])
            return {"loss": loss, "preds": preds[mask].detach(), "true": y[mask]}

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
            "train_preds": output["preds"],
            "train_true": output["true"],
        }

    def training_epoch_end(self, outputs: list):
        """
        Epoch evaluation on train
        :param outputs: list with the data from training steps
        """
        avg_loss = torch.stack([x["loss"] for x in outputs]).mean()
        all_preds = torch.vstack([x["train_preds"] for x in outputs])
        all_targets = torch.hstack([x["train_true"] for x in outputs])
        acc = self.acc_f(all_preds, all_targets)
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
            "val_preds": output["preds"],
            "val_true": output["true"],
        }

    def validation_epoch_end(self, outputs: list):
        """
        Epoch evaluation on val
        :param outputs: list with the data from validation steps
        """
        avg_loss = torch.stack([x["val_loss"] for x in outputs]).mean()
        all_preds = torch.vstack([x["val_preds"] for x in outputs])
        all_targets = torch.hstack([x["val_true"] for x in outputs])
        acc = self.acc_f(all_preds, all_targets)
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
            "test_preds": output["preds"],
            "test_true": output["true"],
        }

    def test_epoch_end(self, outputs: list):
        """
        Epoch evaluation on test
        :param outputs: list with the data from test steps
        """
        avg_loss = torch.stack([x["test_loss"] for x in outputs]).mean()
        all_preds = torch.vstack([x["test_preds"] for x in outputs])
        all_targets = torch.hstack([x["test_true"] for x in outputs])
        acc = self.acc_f(all_preds, all_targets)
        print(
            f"Epoch {self.trainer.current_epoch}, Test_loss: {round(float(avg_loss), 3)}, Test_acc: {round(float(acc), 3)}"
        )
        self.log("test_loss", avg_loss, prog_bar=True, on_epoch=True, on_step=False)
        self.log("test_acc", acc, prog_bar=True, on_epoch=True, on_step=False)
