import torch
from torch import nn
import pytorch_lightning as pl
from pathlib import Path
from typing import Union
from ..cpc.models import CPC_base_model
from .cpc_facebook import load_cpc_features
from .feature_extractor import CPC_feature_extractor, LM_feature_extractor, MFCC_feature_extractor
from torchmetrics import Accuracy, F1Score


class LinearClassifier(nn.Module):
    """
    Simple linear classifier
    """
    def __init__(self, 
                 in_dim: int, 
                 out_dim: int, 
                 num_layers: int, 
                 droupout: float = 0.3):
        """
        :param in_dim: input dimension
        :param out_dim: output dimension
        :param num_layers: number of layers
        :param droupout: probability of dropout between Linear layers, only for num_layers > 2
        """
        super().__init__()
        layers = [nn.Linear(in_dim, out_dim)]
        for _ in range(num_layers - 1):
            layers.append(nn.ReLU())
            layers.append(nn.Dropout(droupout))
            layers.append(nn.Linear(out_dim, out_dim))

        self.model = nn.Sequential(*layers)

    def forward(self, x: torch.tensor) -> torch.tensor:
        return self.model(x)
    


class SeqClassificationModel(pl.LightningModule):
    def __init__(
        self,
        feature_mode: str,
        in_dim: int = 256,
        out_dim: int = 41,
        class_lr: float = 2e-3,
        cpc_ckpt_path: Union[str, Path] = None,
        classifier_layers_num: int = 1,
        emb_mode: str = "c",
        normalize_cpc: bool = True,
        encoder="ResnetEncoder",
        rnn: str = "GRU",
        decoder: str = "Linear",
        class_unit_length: int = 20480,
        include_deep_layers: bool = False
    ):
        super().__init__()
        """
        :param feature_mode: method of encoding the signal, one of {"mfcc", "cpc-random", "cpc-pretrained", 'cpc-facebook', "cpc-fully", "wav2vec2", "hubert"}
        :param cpc_model: if not None, the CPC model that transforms signal for classification
        :param in_dim: input dim to Linear Classifier
        :param out_dim: output dim of Linear Classifier (number of classes)
        :param class_lr: learning rate fot optimizing parameters of the classification model
        :param cpc_ckpt_path: path to the checkpoint of CPC_base_model (if needed)
        :param classifier_layers_num: the number of linear layers in classifier
        :param emb_mode: one of [c, z, c_last] (only relevant for cpc modes)
        :param normalize_cpc: whether to perform L2-normalization to vectors (only to CPC vectors)
        :param class_unit_length: length of the part of the audio, embedding for which will be pooled and one prediction will be taken
        """
        self.save_hyperparameters()

        if feature_mode == "mfcc":
            self.encoder = MFCC_feature_extractor()
        elif feature_mode == "cpc-random":
            cpc_model = CPC_base_model(encoder=encoder, rnn=rnn, decoder=decoder).model
            self.encoder = CPC_feature_extractor(
                cpc_model, emb_mode=("z" if emb_mode=='z' else "c"), normalize=normalize_cpc
            )
            self.encoder.eval()
            self.encoder.requires_grad_(False)
        elif feature_mode == "cpc-pretrained":
            cpc_model = (
                CPC_base_model
                .load_from_checkpoint(cpc_ckpt_path)
                .model
            )
            self.encoder = CPC_feature_extractor(
                cpc_model, emb_mode=emb_mode, normalize=normalize_cpc
            )
            self.encoder.eval()
            self.encoder.requires_grad_(False)
            # self.encoder.pool_emb.train()
        elif feature_mode == "cpc-fully":
            cpc_model = CPC_base_model(encoder=encoder, rnn=rnn, decoder=decoder).model
            self.encoder = CPC_feature_extractor(
                cpc_model, emb_mode=("z" if emb_mode=='z' else "c"), normalize=normalize_cpc
            )
            self.encoder.train()
            self.encoder.requires_grad_(True)
        elif feature_mode == "cpc-facebook":
            cpc_model = load_cpc_features(torch.load(cpc_ckpt_path))
            # normalization inside cpc model
            self.encoder = CPC_feature_extractor(
                cpc_model, emb_mode=("z" if emb_mode=='z' else "c"), normalize=False
            )
            self.encoder.eval()
            self.encoder.requires_grad_(False)
        elif feature_mode == "wav2vec2" or feature_mode == "hubert":
            self.encoder = LM_feature_extractor(
                model=feature_mode
            )
            self.encoder.model.eval()
            self.encoder.model.requires_grad_(False)
            self.encoder.pool_emb.train()

        self.feature_mode = feature_mode
        self.include_deep_layers=include_deep_layers
        self.emb_mode = emb_mode
        self.classifier = LinearClassifier(in_dim, out_dim, classifier_layers_num)
        self.class_lr = class_lr
        self.out_dim = out_dim
        self.unit_length = class_unit_length
        self.loss_f = nn.CrossEntropyLoss()

    def forward(self, x):
        
        emb = self.encoder(x) #[B, #windows, emb_dim]
        # if sequence classification, we need to pool one sequence embedding
        if self.emb_mode in ['c', 'z', 'z_deep', 'c_deep', 'z&c']:
            emb = emb.mean(dim=1)
        elif self.emb_mode == 'c_last':
            emb = emb[:, -1, :]
        preds = self.classifier(emb)
        return preds
    
    def form_random_batch(self, x: torch.tensor, mask: torch.tensor) -> torch.tensor:
        """
        sample random sequence of length self.unit_length (20480 by default) from the audio
        """
        x_batch = []
        # for each audio, remove padding and select random sequence of length 20480
        for i in range(x.shape[0]):
            sig = x[i, :, mask[i]]
            start_ind = torch.randint(0, max(sig.shape[-1] - self.unit_length, 1), size=(1,))
            sig = sig[:, start_ind:start_ind + self.unit_length]
            if sig.shape[-1] < self.unit_length:
                sig = torch.nn.functional.pad(sig, (0, self.unit_length-sig.shape[-1]))
            x_batch.append(sig)
        # stacking sampled audios
        return torch.stack(x_batch, dim=0)
    
    def training_step(
        self, batch: torch.tensor, batch_nb: int
    ) -> dict[str, torch.tensor]:
        """
        Training step

        train on random sequences of length self.unit_length 

        :param batch: batched audio data
        :param batch_nb: index of current batch
        :return: dict with train loss and predictions for the current batch
        """
        x, mask, y = batch
        x_batch = self.form_random_batch(x, mask)

        # getting predictions and computing loss
        res = self(x_batch)
        res = res.view(res.shape[0], res.shape[-1]) 
        loss = self.loss_f(res, y)
 
        return {
                "loss": loss,
                "train_tp": sum(torch.argmax(res, dim=-1) == y),
                "train_all": y.shape[0],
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

        validate on full sequencies - predict label for each window of length 20480, rake the most popular prediction

        :param batch: batched audio data
        :param batch_nb: index of current batch
        :return: dict with val loss and predictions for the current batch
        """
        all_preds = []
        expanded_labels = []
        TPs = []

        x, mask, y = batch

        # separate predictions for each segment of length 20480
        for i in range(x.shape[0]):
            real_label = y[i]

            real_sig = x[i, :, mask[i]] #[1, N]
            windows = real_sig[:, :(real_sig.shape[1] // self.unit_length * self.unit_length)].view(real_sig.shape[1] // self.unit_length, -1).unsqueeze(1) #[sig.shape//20480, 1, 20480]

            seq_preds = self(windows).view(-1, self.out_dim) # shape [sig.shape//20480,  out_dim]
            all_preds.append(seq_preds)

            # take the most popular prediction for calculating accuracy
            label_preds = torch.argmax(seq_preds, dim=1) # shape [sig.shape//20480,]
            total_pred, _ = torch.mode(label_preds) # 1 prediction for the whole signal x[i]
            TPs.append(total_pred == real_label)    
            expanded_labels.extend([real_label for _ in range(seq_preds.shape[0])]) # add list with labels for current windows

        # concat all separate sequences predictions and their labels for calculating loss
        all_preds = torch.cat(all_preds, dim=0)
        all_labels = torch.stack(expanded_labels, dim=0)

        loss = self.loss_f(all_preds, all_labels)

        window_preds = torch.argmax(all_preds, dim=1)
            
        return {
                    "val_loss": loss,
                    "val_tp_full": sum(TPs),
                    "val_all_full": y.shape[0],
                    "val_tp_cut": sum(window_preds == all_labels),
                    "val_all_cut": all_preds.shape[0],
                }

    def validation_epoch_end(self, outputs: list):
        """
        Epoch evaluation on val
        :param outputs: list with the data from validation steps
        """
        avg_loss = torch.stack([x["val_loss"] for x in outputs]).mean()
        acc_full = sum([x["val_tp_full"] for x in outputs]) / sum([x["val_all_full"] for x in outputs])
        acc_cut = sum([x["val_tp_cut"] for x in outputs]) / sum([x["val_all_cut"] for x in outputs])
        print(
            f"Epoch {self.trainer.current_epoch}, Val_loss: {round(float(avg_loss), 3)}, Val_acc: {round(float(acc_full), 3)}, Val_acc_win: {round(float(acc_cut), 3)}"
        )
        self.log("val_loss", avg_loss, prog_bar=True, on_epoch=True, on_step=False)
        self.log("val_acc", acc_full, prog_bar=True, on_epoch=True, on_step=False)
        self.log("val_acc_windows", acc_cut, prog_bar=True, on_epoch=True, on_step=False)

    def configure_optimizers(self):
        """Define optimizers and LR schedulers."""
        if self.feature_mode in ["cpc-fully", "wav2vec2", "hubert"] or self.include_deep_layers==True:
            params = [
                {"params": self.encoder.parameters(), "lr": 2e-4},
                {"params": self.classifier.parameters(), "lr": self.class_lr},
            ]
        else:
            params = [{"params": self.classifier.parameters(), "lr": self.class_lr}]

        optimizer = torch.optim.AdamW(params)

        lr_scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, mode="max", factor=0.1, patience=3, verbose=True
        )
        lr_dict = {
            "scheduler": lr_scheduler,
            "interval": "epoch",
            "frequency": 1,
            "monitor": "val_acc",
        }

        return [optimizer], [lr_dict]

    def test_step(self, batch: torch.tensor, batch_nb: int) -> dict[str, torch.tensor]:
        """
         Test step
        :param batch: batched audio data
        :param batch_nb: index of current batch
        :return: dict with test loss and predictions for the current batch
        """
        all_preds = []
        expanded_labels = []
        TPs = []

        x, mask, y = batch

        full_total_preds = []
        # separate predictions for each segment of length 20480
        for i in range(x.shape[0]):
            real_label = y[i]

            real_sig = x[i, :, mask[i]] #[1, N]
            windows = real_sig[:, :(real_sig.shape[1] // self.unit_length * self.unit_length)].view(real_sig.shape[1] // self.unit_length, -1).unsqueeze(1) #[sig.shape//20480, 1, 20480]

            seq_preds = self(windows).view(-1, self.out_dim) # shape [sig.shape//20480,  out_dim]
            all_preds.append(seq_preds)

            # take the most popular prediction for calculating accuracy
            label_preds = torch.argmax(seq_preds, dim=1) # shape [sig.shape//20480,]
            total_pred, _ = torch.mode(label_preds) # 1 prediction for the whole signal x[i]
            full_total_preds.append(total_pred)
            TPs.append(total_pred == real_label)    
            expanded_labels.extend([real_label for _ in range(seq_preds.shape[0])]) # add list with labels for current windows

        # concat all separate sequences predictions and their labels for calculating loss
        all_preds = torch.cat(all_preds, dim=0)
        all_labels = torch.stack(expanded_labels, dim=0)

        loss = self.loss_f(all_preds, all_labels)

        window_preds = torch.argmax(all_preds, dim=1)
            
        full_total_preds = torch.stack(full_total_preds, dim=0)
        return {
                    "test_loss": loss,
                    "test_tp_full": sum(TPs),
                    "test_all_full": y.shape[0],
                    "test_tp_cut": sum(window_preds == all_labels),
                    "test_all_cut": all_preds.shape[0],
                    "preds": full_total_preds.flatten(),
                    "targets": y.flatten()
                }

    def test_epoch_end(self, outputs: list):
        """
        Epoch evaluation on test
        Accuracy for classifying full audios and 1.28 sec. windows.
        :param outputs: list with the data from test steps
        """
        avg_loss = torch.stack([x["test_loss"] for x in outputs]).mean()
        acc_full = sum([x["test_tp_full"] for x in outputs]) / sum([x["test_all_full"] for x in outputs])
        acc_cut = sum([x["test_tp_cut"] for x in outputs]) / sum([x["test_all_cut"] for x in outputs])

        all_preds = torch.hstack([x['preds'] for x in outputs])
        all_targets = torch.hstack([x['targets'] for x in outputs])
        acc_f  = Accuracy(task='multiclass', num_classes=self.out_dim).to(self.device)
        acc_f_b  = Accuracy(task='multiclass', average='weighted', num_classes=self.out_dim).to(self.device)
        f1_f = F1Score(task='multiclass', num_classes=self.out_dim, average='weighted').to(self.device)
        acc_full2 = acc_f(all_preds, all_targets)
        acc_balanced = acc_f_b(all_preds, all_targets)
        f1_score = f1_f(all_preds, all_targets)
        print(
            f"Epoch {self.trainer.current_epoch}, Test_loss: {round(float(avg_loss), 3)}, Test_acc: {round(float(acc_full), 3)}, Test_acc_win: {round(float(acc_cut), 3)}"
        )
        self.log("test_loss", avg_loss, prog_bar=True, on_epoch=True, on_step=False)
        self.log("test_acc", acc_full, prog_bar=True, on_epoch=True, on_step=False)
        self.log("test_acc_windows", acc_cut, prog_bar=True, on_epoch=True, on_step=False)
        self.log("test_acc2", acc_full2, prog_bar=True, on_epoch=True, on_step=False)
        self.log("test_acc_balanced", acc_balanced, prog_bar=True, on_epoch=True, on_step=False)
        self.log("test_f1", f1_score, prog_bar=True, on_epoch=True, on_step=False)



class PhonemeClassificationModel(pl.LightningModule):
    def __init__(
        self,
        feature_mode: str,
        in_dim: int = 256,
        out_dim: int = 41,
        class_lr: float = 2e-3,
        cpc_ckpt_path: Union[str, Path] = None,
        classifier_layers_num: int = 1,
        emb_mode: str = "c",
        normalize_cpc: bool = True,
        encoder="ResnetEncoder",
        rnn: str = "GRU",
        decoder: str = "Linear",
        include_deep_layers: bool = False
    ):
        super().__init__()
        """
        :param feature_mode: method of encoding the signal, one of {"mfcc", "cpc-random", "cpc-pretrained", "cpc-fully", 'cpc-facebook'}
        :param cpc_model: if not None, the CPC model that transforms signal for classification
        :param in_dim: input dim to Linear Classifier
        :param out_dim: output dim of Linear Classifier (number of classes)
        :param class_lr: learning rate fot optimizing parameters of the classification model
        :param cpc_ckpt_path: path to the checkpoint of CPC_base_model (if needed)
        :param classifier_layers_num: the number of linear layers in classifier
        :param emb_mode: one of [c, z, c_last] (only relevant for cpc modes)
        :param normalize_cpc: whether to perform L2-normalization to vectors (only to CPC vectors)
        """
        self.save_hyperparameters()
        if feature_mode == "mfcc":
            self.encoder = MFCC_feature_extractor()
        elif feature_mode == "cpc-random":
            cpc_model = CPC_base_model(encoder=encoder, rnn=rnn, decoder=decoder).model
            self.encoder = CPC_feature_extractor(
                cpc_model, emb_mode=("z" if emb_mode=='z' else "c"), normalize=normalize_cpc
            )
            self.encoder.eval()
            self.encoder.requires_grad_(False)
        elif feature_mode == "cpc-pretrained":
            cpc_model = (
                CPC_base_model
                .load_from_checkpoint(cpc_ckpt_path)
                .model
            )
            self.encoder = CPC_feature_extractor(
                cpc_model, emb_mode=emb_mode, normalize=normalize_cpc
            )
            self.encoder.eval()
            self.encoder.requires_grad_(False)
        elif feature_mode == "cpc-fully":
            cpc_model = CPC_base_model(encoder=encoder, rnn=rnn, decoder=decoder).model
            self.encoder = CPC_feature_extractor(
                cpc_model, emb_mode=("z" if emb_mode=='z' else "c"), normalize=normalize_cpc
            )
            self.encoder.train()
            self.encoder.requires_grad_(True)
        elif feature_mode == "cpc-facebook":
            cpc_model = load_cpc_features(torch.load(cpc_ckpt_path))
            # normalization inside cpc model
            self.encoder = CPC_feature_extractor(
                cpc_model, emb_mode=("z" if emb_mode=='z' else "c"), normalize=False
            )
            self.encoder.model.eval()
            self.encoder.model.requires_grad_(False)
            self.encoder.pool_emb.train()

        self.feature_mode = feature_mode
        self.emb_mode = emb_mode
        self.include_deep_layers = include_deep_layers

        self.classifier = LinearClassifier(in_dim, out_dim, classifier_layers_num)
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

        # separate embeddings for all timestamps in the sequence
        # mask for identifying padding
        x, mask, y = batch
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
        if self.feature_mode in ["cpc-fully", "wav2vec2", "hubert"] or self.include_deep_layers==True:
            params = [
                {"params": self.encoder.parameters(), "lr": 2e-4},
                {"params": self.classifier.parameters(), "lr": self.class_lr},
            ]
        else:
            params = [{"params": self.classifier.parameters(), "lr": self.class_lr}]

        optimizer = torch.optim.AdamW(params)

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


class VerificationModel(pl.LightningModule):
    pass
