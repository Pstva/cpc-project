import torch
from torch import nn
import pytorch_lightning as pl
from .loss import info_nce_loss, sample_positive_negative_ind
from typing import Callable, Tuple
from math import ceil, floor
import torch.nn.functional as F


def make_conv1d_layer(c_in, c_out, kernel_size, stride, padding):
    return nn.Sequential(
        nn.Conv1d(c_in, c_out, kernel_size=kernel_size, stride=stride, padding=padding),
        nn.BatchNorm1d(c_out),
        nn.ReLU(),
    )


class CPCEncoder(nn.Module):
    """
    Encoder network for encoding the signal.
    Encoder consists of five convolutional layers with strides [5, 4, 2, 2, 2],
    filter-sizes [10, 8, 4, 4, 4] and 512 hidden units with ReLU activations.
    Total downsampling factor of the network is 160, so, for the signal with sample rate=16000,
    there is a feature vector for every 10ms of speech.
    """

    def __init__(self, hidden_dim: int = 512):
        """
        :param hidden_dim: the dimensionality of the output embeddings
        """
        super().__init__()
        self.model = nn.Sequential(
            make_conv1d_layer(1, hidden_dim, 10, 5, 3),
            make_conv1d_layer(hidden_dim, hidden_dim, 8, 4, 2),
            make_conv1d_layer(hidden_dim, hidden_dim, 4, 2, 1),
            make_conv1d_layer(hidden_dim, hidden_dim, 4, 2, 1),
            make_conv1d_layer(hidden_dim, hidden_dim, 4, 2, 1),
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
        x = self.model(x)
        return x


class ResnetBlock(nn.Module):
    """
    resnet block for Encoder
    """

    def __init__(self, c_in: int, c_out: int, kernel_size: int, stride: int):
        """
        :param c_in: input channels
        :param c_out: output channels
        :param kernel_size: kernel size of the convolution
        :param stride: stride of the convolution
        Padding is also added for reducing the signal dimensionality only by stride. Padding is calculated as follows:
        padding = (stride * (output_dim - 1) - input_dim + filter_size)/2
        We want: output_dim = input_dim // stride, so: padding = (filter_size - stride) / 2
        """
        super().__init__()
        pad_left, pad_right = ceil((kernel_size - stride) / 2), floor(
            (kernel_size - stride) / 2
        )
        # skip connection (downsample input) if needed
        if stride != 1 and c_in != c_out:
            self.downsample = nn.Sequential(
                nn.ConstantPad1d((pad_left, pad_right), 0),
                nn.Conv1d(
                    in_channels=c_in,
                    out_channels=c_out,
                    kernel_size=kernel_size,
                    stride=stride,
                    bias=False,
                ),
                nn.BatchNorm1d(c_out),
            )
        else:
            self.downsample = None

        # basic block
        pad_left, pad_right = ceil((kernel_size - stride) / 2), floor(
            (kernel_size - stride) / 2
        )
        self.block = nn.Sequential(
            # тут такой паддинг из-за четных сверток
            nn.ConstantPad1d((pad_left, pad_right), 0),
            nn.Conv1d(
                in_channels=c_in,
                out_channels=c_out,
                kernel_size=kernel_size,
                stride=stride,
            ),
            nn.BatchNorm1d(c_out),
            nn.ReLU(),
            nn.Conv1d(
                in_channels=c_out,
                out_channels=c_out,
                kernel_size=3,
                padding=1,
                stride=1,
            ),
            nn.BatchNorm1d(c_out),
        )

    def forward(self, x: torch.tensor) -> torch.tensor:
        """
        :param x: torch.tensor of shape [B, C_in, N]
        where
            B - batch size
            C - channels
            N - length
        :return: torch.tensor of shape [B, C_out, N // stride]
        """
        identity = x
        if self.downsample is not None:
            identity = self.downsample(x)
        out = self.block(x)
        out += identity
        return F.relu(out)


class CPCResnetEncoder(nn.Module):
    """
    Encoder network for encoding the signal.
    Encoder consists of five convolutional layers with strides [5, 4, 2, 2, 2],
    filter-sizes [10, 8, 4, 4, 4] and 512 hidden units with ReLU activations.
    Total downsampling factor of the network is 160, so, for the signal with sample rate=16000,
    there is a feature vector for every 10ms of speech.
    """

    def __init__(self, hidden_dim: int = 512):
        """
        :param hidden_dim: the dimensionality of the output embeddings
        """
        super().__init__()
        self.model = nn.Sequential(
            ResnetBlock(1, hidden_dim // 16, 10, 5),
            ResnetBlock(hidden_dim // 16, hidden_dim // 8, 8, 4),
            ResnetBlock(hidden_dim // 8, hidden_dim // 4, 4, 2),
            ResnetBlock(hidden_dim // 4, hidden_dim // 2, 4, 2),
            ResnetBlock(hidden_dim // 2, hidden_dim, 4, 2),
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
        x = self.model(x)
        return x


class CPCResnetEncoderBig(nn.Module):
    """
    Encoder network for encoding the signal.
    Encoder consists of five convolutional layers with strides [5, 4, 2, 2, 2],
    filter-sizes [10, 8, 4, 4, 4] and 512 hidden units with ReLU activations.
    Total downsampling factor of the network is 160, so, for the signal with sample rate=16000,
    there is a feature vector for every 10ms of speech.
    """

    def __init__(self, hidden_dim: int = 512):
        """
        :param hidden_dim: the dimensionality of the output embeddings
        """
        super().__init__()
        self.model = nn.Sequential(
            ResnetBlock(1, hidden_dim, 10, 5),
            ResnetBlock(hidden_dim, hidden_dim, 8, 4),
            ResnetBlock(hidden_dim, hidden_dim, 4, 2),
            ResnetBlock(hidden_dim, hidden_dim, 4, 2),
            ResnetBlock(hidden_dim, hidden_dim, 4, 2),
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
        x = self.model(x)
        return x


class CPCDecoder(nn.Module):
    """
    Decoder for predicting signal embeddings from the future on the base of the context embeddings from RNN
    """

    def __init__(self, k: int = 12, in_dim: int = 256, out_dim: int = 512):
        """
        :param k: number of timestamps in the future to predict given the context c
        :param in_dim: input dimension (dimensionality of context embedding after RNN model)
        :param out_dim: output dimension (dimensionality of signal embedding after Encoder)
        """
        super().__init__()
        self.k = k
        self.Ws = nn.ModuleList([nn.Linear(in_dim, out_dim) for _ in range(k)])

    def forward(self, x: torch.tensor) -> torch.tensor:
        """
        :param x: context embedding from RNN, torch.tensor of shape [B, N, X_in]
        where
            B - batch size
            N - the number of audio windows
            X_in - the dimensionality of context embedding
        :return: predicted torch.tensor of shape [B, N, k, X_out]
        where
            B - batch size
            N - the number of signals
            k - the number of timestamps predicted
            X_out - the dimensionality of signal embedding
        """
        z_predictions = []
        for i in range(self.k):
            z_pred = self.Ws[i](x)
            z_predictions.append(z_pred)
        return torch.stack(z_predictions, dim=2)


class CPC(nn.Module):
    """
    full model for Contrastive Predicting Coding
    """

    def __init__(
        self,
        emb_dim: int = 512,
        context_dim: int = 256,
        K: int = 12,
        encoder="ResnetEncoder",
        rnn="GRU",
        decoder="Linear",
    ):
        """
        :param emb_dim: size of embeddings (output dim after encoder)
        :param context_dim: size of context embeddings (output dim after rnn)
        :param k: number of timestamps to predict in the future
        :param encoder: type of Encoder in CPC model
        :param rnn: type of RNN in CPC model
        :param decoder: type of decoders (predicting next timestamps) in CPC model
        """
        super().__init__()
        encoders = {
            "ResnetEncoder": CPCResnetEncoder,
            "BigResnetEncoder": CPCResnetEncoderBig,
            "BasicEncoder": CPCEncoder,
        }
        decoders = {"Linear": CPCDecoder}

        if encoder not in encoders:
            raise ValueError(f"Unknown Encoder, can be one of {encoders.keys()}")

        self.encoder = encoders[encoder](emb_dim)

        if rnn == "GRU":
            self.rnn = nn.GRU(
                input_size=emb_dim, hidden_size=context_dim, batch_first=True
            )
        else:
            raise ValueError(f"Unknown RNN, can be one [GRU]")
        self.decoder = decoders[decoder](k=K, in_dim=context_dim, out_dim=emb_dim)

        self.K = K

    def forward(self, x: torch.tensor) -> Tuple[torch.tensor, torch.tensor]:
        """
        :param x: torch.tensor of shape [B, C, N]
        where
            B - batch size
            C - number of audio channels (=1)
            N - length of audio signal
        :return:
            Tuple[z_emb, z_emb]:
                z_emb: torch.tensor of shape [B, N, emb_dim] - output from Encoder
                z_pred: torch.tensor of shape [B, N, context_dim] - output from RNN
        """
        # embeddings for the signals
        # shape [B, N, emb_dim]
        z_emb = self.encoder(x).transpose(1, 2)
        # context embeddings from rnn
        # shape [B, N, context_dim]
        c_emb, _ = self.rnn(z_emb)
        return z_emb, c_emb

    def predict(self, x: torch.tensor) -> torch.tensor:
        """
        :param x: c_emb - torch.tensor of shape [B, N, context_dim]
        :return:
            z_pred: torch.tensor of shape [B, N, K, emb_dim] - predicted embeddings from Decoder
        """
        # predicted embeddings from context vectors for each k from 0 to self.K-1
        # shape [B, N, self.K, emb_dim]
        z_pred = self.decoder(x)
        return z_pred


class CPC_base_model(pl.LightningModule):
    """
    pytorch_lightning module for trainining CPC model
    """

    def __init__(
        self,
        emb_dim: int = 512,
        context_dim: int = 256,
        K: int = 12,
        positive_examples_per_batch: int = 10,
        negative_examples_per_positive: int = 128,
        neg_samples_mode: str = "include-current",
        encoder: str = "ResnetEncoder",
        rnn: str = "GRU",
        decoder: str = "Linear",
        optimizer: str = "Adam"
    ):
        """
        :param emb_dim: size of embeddings (output dim after encoder)
        :param context_dim: size of context embeddings (output dim after rnn)
        :param K: number of timestamps to predict in the future
        :param positive_examples_per_batch: number of positive samples to derive from each sequence on each step
            (-1 for just using the whole batch as positive examples)
        :param negative_examples_per_positive: number of negative samples per positive example to use in computing info_nce_loss
        :param neg_samples_mode: method of sampling negative examples, one of ['same-sequence', 'include-current', 'exclude-current']
        :param encoder: type of Encoder in CPC model
        :param rnn: type of RNN in CPC model
        :param decoder: type of decoders (predicting next timestamps) in CPC model
        """
        super().__init__()
        self.save_hyperparameters()
        self.n_pos = positive_examples_per_batch
        self.n_neg = negative_examples_per_positive
        self.K = K
        self.model = CPC(
            emb_dim=emb_dim,
            context_dim=context_dim,
            K=K,
            encoder=encoder,
            rnn=rnn,
            decoder=decoder,
        )
        self.neg_samples_mode = neg_samples_mode
        self.optimizer = optimizer

    def forward(
        self, x: torch.tensor, deterministic=False
    ) -> Tuple[list[torch.tensor], list[torch.tensor]]:
        """
        :param x: torch.tensor of shape [B, C, N]
        where
            B - batch size
            C - number of audio channels (=1)
            N - length of audio signal

        for each signal i=0...B-1, negative samples are derived from all other signals j!=i
        :param deterministic: if True, indices for positive and negative samples are derived deterministically
        :return: (losses, accs)
        """
        z_emb, c_emb = self.model(x)
        B, N, emb_dim = z_emb.shape

        losses, accs = [], []

        pos_win_idx, neg_b_idx, neg_win_idx = sample_positive_negative_ind(
            B,
            N - self.K,
            self.n_pos,
            self.n_neg,
            random_seed=(2147483647 if deterministic else None),
            neg_samples_mode=self.neg_samples_mode,
        )

        # selecting c_t
        positive_c_emb = c_emb[
            torch.arange(0, B).view(-1, 1), pos_win_idx, :
        ]  # [B, positive_num, emb_dim]
        # predicting query (K predictions of z_pred for positive samples)
        positive_preds = self.model.predict(
            positive_c_emb
        )  # [B, positive_num, K, emb_dim]

        # # selecting negative examples (same for all k)
        # negative_z_emb = z_emb[
        #     neg_b_idx, neg_win_idx, :
        # ]  # [negative_num, B, positive_num, emb_dim]
        # negative_z_emb = negative_z_emb.permute(1, 2, 0, 3).reshape(-1, self.n_neg, emb_dim)

        for k in range(self.K):
            # taking positive examples for kth timestamp (z_{t+k})
            positive_z_emb = z_emb[
                torch.arange(0, B).view(-1, 1), pos_win_idx + k + 1, :
            ]  # [B, positive_num, emb_dim]
            positive_z_emb = positive_z_emb.reshape(-1, emb_dim)
            # taking negative examples for kth timestamp (z_{n+k})
            negative_z_emb = z_emb[
                neg_b_idx, neg_win_idx + k + 1, :
            ]  # [negative_num, B, positive_num, emb_dim]
            negative_z_emb = negative_z_emb.permute(1, 2, 0, 3).reshape(
                -1, self.n_neg, emb_dim
            )

            # taking prediction for c_{t+k}
            query = positive_preds[:, :, k, :].reshape(-1, emb_dim)

            # calculating loss and accuracy for a given k
            k_loss, k_acc = info_nce_loss(query, positive_z_emb, negative_z_emb)
            losses.append(k_loss)
            accs.append(k_acc)

        return losses, accs

    def run_step(
        self, batch: torch.tensor, batch_nb: int, deterministic: bool = False
    ) -> dict[str, torch.tensor]:
        """
        step
        :param batch: batched audio data
        :param batch_nb: index of current batch
        :param deterministic
        :return: dict with loss and accuracies for the current batch
        """
        x = batch
        losses, accs = self(x, deterministic=deterministic)
        loss = torch.stack(losses).mean()
        all_accs = torch.stack(accs)
        avg_acc = torch.stack(accs).mean()
        return {"loss": loss, "avg_acc": avg_acc, "accs": all_accs}

    def training_step(
        self, batch: torch.tensor, batch_nb: int
    ) -> dict[str, torch.tensor]:
        """
        Training step
        :param batch: batched audio data
        :param batch_nb: index of current batch
        :return: dict with loss and accuracies for the current batch
        """
        output = self.run_step(batch, batch_nb, deterministic=False)
        return {
            "loss": output["loss"],
            "train_accs": output["accs"],
            "train_avg_acc": output["avg_acc"],
        }

    def training_epoch_end(self, outputs: list):
        """
        Epoch evaluation on train
        :param outputs: list with the data from training steps
        """
        avg_loss = torch.stack([x["loss"] for x in outputs]).mean()
        avg_acc = torch.stack([x["train_avg_acc"] for x in outputs]).mean()
        print(
            f"Epoch {self.trainer.current_epoch}, Train_loss: {round(float(avg_loss), 3)}, Train_acc: {round(float(avg_acc), 3)}"
        )
        self.log("train_loss", avg_loss, prog_bar=True, on_epoch=True, on_step=False)
        self.log("train_avg_acc", avg_acc, prog_bar=True, on_epoch=True, on_step=False)

        all_accs = torch.stack([x["train_accs"] for x in outputs])
        for k in range(self.K):
            acc_k = all_accs[:, k].mean()
            self.log(
                f"train_acc_{k+1}", acc_k, prog_bar=True, on_epoch=True, on_step=False
            )

    def validation_step(
        self, batch: torch.tensor, batch_nb: int
    ) -> dict[str, torch.tensor]:
        """
        Validation step
        :param batch: batched audio data
        :param batch_nb: index of current batch
        :return: dict with validation loss for the current batch
        """
        # evaluation is deterministic
        output = self.run_step(batch, batch_nb, deterministic=True)
        return {
            "val_loss": output["loss"],
            "val_accs": output["accs"],
            "val_avg_acc": output["avg_acc"],
        }

    def validation_epoch_end(self, outputs):
        """
        Epoch evaluation on validation
        :param outputs: list with the data from validation steps
        """
        avg_loss = torch.stack([x["val_loss"] for x in outputs]).mean()
        avg_acc = torch.stack([x["val_avg_acc"] for x in outputs]).mean()
        print(
            f"Epoch {self.trainer.current_epoch}, Val_loss: {round(float(avg_loss), 3)}, Val_acc: {round(float(avg_acc), 3)}"
        )
        self.log("val_loss", avg_loss, prog_bar=True, on_epoch=True, on_step=False)
        self.log("val_avg_acc", avg_acc, prog_bar=True, on_epoch=True, on_step=False)

        all_accs = torch.stack([x["val_accs"] for x in outputs])
        for k in range(self.K):
            acc_k = all_accs[:, k].mean()
            self.log(
                f"val_acc_{k+1}", acc_k, prog_bar=True, on_epoch=True, on_step=False
            )

    def configure_optimizers(self):
        """Define optimizers and LR schedulers."""
        if self.optimizer == "Adam":
            optimizer = torch.optim.Adam(
                self.model.parameters(), lr=2e-4, weight_decay=5e-4
            )
        elif self.optimizer == "AdamW":
            optimizer = torch.optim.Adam(
                self.model.parameters(), lr=2e-4
            )
        lr_scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, mode="max", factor=0.1, patience=3, verbose=True
        )
        lr_dict = {
            "scheduler": lr_scheduler,
            "interval": "epoch",
            "frequency": 1,
            "monitor": "val_avg_acc",
        }

        return [optimizer], [lr_dict]


#
#
# class CPC_aug_model(CPC_base_model):
#     def __init__(
#         self,
#         emb_dim: int = 512,
#         context_dim: int = 256,
#         K: int = 12,
#         positive_examples_per_batch: int = 10,
#         negative_examples_per_positive: int = 128,
#         neg_samples_mode: str = 'include-current',
#         augmentation: Callable = None,
#         augmenation_mode: str = None
#     ):
#         """
#         :param emb_dim: size of embeddings (output dim after encoder)
#         :param context_dim: size of context embeddings (output dim after rnn)
#         :param K: number of timestamps to predict in the future
#         :param positive_examples_per_batch: number of positive samples to derive from each sequence on each step
#             (-1 for just using the whole batch as positive examples)
#         :param negative_examples_per_positive: number of negative samples per positive example to use in computing info_nce_loss
#         :param neg_samples_mode: method of sampling negative examples, one of ['same-sequence', 'include-current', 'exclude-current']
#         :param augmentation: function that perform augmentation
#         :param augmenation_mode: method of augmenting the positive and negative examples, one of ['past', 'past+future']
#         """
#         super().__init__()
#         self.n_pos = positive_examples_per_batch
#         self.n_neg = negative_examples_per_positive
#         self.K = K
#         self.model = CPC(emb_dim=emb_dim, context_dim=context_dim, K=K)
#         self.neg_samples_mode = neg_samples_mode
#         self.aug_f = augmentation
#         self.aug_mode = augmenation_mode
#
#     def forward(
#         self, x: torch.tensor, deterministic=False
#     ) -> (list[torch.tensor], list[torch.tensor]):
#         """
#         :param x: torch.tensor of shape [B, C, N]
#         where
#             B - batch size
#             C - number of audio channels (=1)
#             N - length of audio signal
#
#         for each signal i=0...B-1, negative samples are derived from all other signals j!=i
#         :param deterministic: if True, indices for positive and negative samples are derived deterministically
#         :return: (losses, accs)
#         """
#         if self.aug_f is not None:
#             if self.aug_mode == 'past':
#                 x_past = self.aug_f(x)
#                 z_emb_past, c_emb_past = self.model(x_past)
#                 z_emb_future, c_emb_future = self.model(x)
#             elif self.aug_mode == 'future':
#                 x_past = self.aug_f(x)
#                 x_future = self.aug_f(x)
#                 z_emb_past, c_emb_past = self.model(x_past)
#                 z_emb_future, c_emb_future = self.model(x_future)
#         else:
#             # no augmentations
#             z_emb_past, c_emb_past = self.model(x)
#             z_emb_future, c_emb_future = z_emb_past, c_emb_past
#
#         B, N, emb_dim = z_emb_past.shape
#
#         losses, accs = [], []
#
#         pos_win_idx, neg_b_idx, neg_win_idx = sample_positive_negative_ind(
#             B,
#             N - self.K,
#             self.n_pos,
#             self.n_neg,
#             random_seed=(2147483647 if deterministic else None),
#             neg_samples_mode=self.neg_samples_mode
#         )
#
#         # selecting c_t
#         positive_c_emb = c_emb_past[
#                          torch.arange(0, B).view(-1, 1), pos_win_idx, :
#                          ]  # [B, positive_num, emb_dim]
#         # predicting query (K predictions of z_pred for positive samples)
#         positive_preds = self.model.predict(
#             positive_c_emb
#         )  # [B, positive_num, K, emb_dim]
#
#         for k in range(self.K):
#             # taking positive examples for kth timestamp (z_{t+k})
#             positive_z_emb = z_emb_future[
#                      torch.arange(0, B).view(-1, 1), pos_win_idx + k + 1, :
#                  ]  # [B, positive_num, emb_dim]
#             positive_z_emb = positive_z_emb.reshape(-1, emb_dim)
#             # taking negative examples for kth timestamp (z_{n+k})
#             negative_z_emb = z_emb_future[
#                              neg_b_idx, neg_win_idx + k + 1, :
#                              ]  # [negative_num, B, positive_num, emb_dim]
#             negative_z_emb = negative_z_emb.permute(1, 2, 0, 3).reshape(-1, self.n_neg, emb_dim)
#
#             # taking prediction for c_{t+k}
#             query = positive_preds[:, :, k, :].reshape(-1, emb_dim)
#
#             # calculating loss and accuracy for a given k
#             k_loss, k_acc = info_nce_loss(query, positive_z_emb, negative_z_emb)
#             losses.append(k_loss)
#             accs.append(k_acc)
#
#         return losses, accs
