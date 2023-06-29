import pytorch_lightning as pl
from .models import CPC_base_model
import os
from torch.utils.data import DataLoader
from pytorch_lightning.callbacks.early_stopping import EarlyStopping
from pytorch_lightning.callbacks import ModelCheckpoint
from ..utils import set_seed
from .data import BatchSampler, LibriSpeech, LibriSpeechOverlap, StackedLibriSpeechOverlap, VoxcelebDataset
from pytorch_lightning import loggers as pl_loggers
import hydra
from omegaconf import DictConfig, OmegaConf
from .aug import AudioAug


available_models = {"cpc_base_model": CPC_base_model}
available_samplers = ["same-sequence", "same-speaker", "mixed-speaker"]
available_data_modes = ["non-overlap", "random-overlap"]
available_augmentations = ["reverb", "add", "pitch"]


@hydra.main(version_base=None, config_path="../../conf/cpc", config_name="config")
def train_model(args: DictConfig):
    # fixing seed
    set_seed(args.model_params.seed)
    # defining the model
    assert (
        args.model.model_type in available_models
    ), f"model-type {args.model.model_type} not in available models, can be one of f{available_models.keys()}"
    assert (
        args.sample.sampler_type in available_samplers
    ), f"sampler-type {args.sample.sampler_type} not in available samplers, can be one of f{available_samplers}"

    assert (
        args.data.data_mode in available_data_modes
    ), f"data-mode {args.data.data_mode} not in available data-modes, can be one of f{available_data_modes}"

    if args.sample.sampler_type == "same-sequence":
        neg_samples_mode = "same-sequence"
    elif bool(args.sample.sampler_include_current):
        neg_samples_mode = "include-current"
    else:
        neg_samples_mode = "exclude-current"

    pl_model = available_models[args.model.model_type](
        emb_dim=args.model_params.emb_dim,
        context_dim=args.model_params.context_dim,
        K=args.K,
        positive_examples_per_batch=args.model_params.n_pos,
        negative_examples_per_positive=args.model_params.n_neg,
        neg_samples_mode=neg_samples_mode,
        encoder=args.architecture.encoder,
        rnn=args.architecture.rnn,
        decoder=args.architecture.decoder,
        optimizer=args.optimizer,
        encoder_extra_conv_n=args.architecture.encoder_extra_conv_n
    )

    if args.aug == "" or args.aug is None:
        aug = None
    else:
        aug = {}
        for i, group_augs in args.aug.groups.items():  # ex: {1: "past, future_pos"}
            assert len(group_augs) > 0, f"Zero value for aug group {i}"
            group_augs_splitted = group_augs.split(",")
            for a in group_augs_splitted:
                assert a in [
                    "past",
                    "future_pos",
                    "future_neg",
                ], f"aug group {i}: unknown seq part {a}"

            if len(tuple(args.aug.augs[i])) == 0:
                aug[tuple(group_augs_splitted)] = None
            else:
                aug_funcs = args.aug.augs[i].split(",")  # ex: {1: "pitch,add,reverb"}
                for a in aug_funcs:
                    assert (
                        a in available_augmentations
                    ), f"aug func {a}: unknown  augmentation, can be one of {available_augmentations}"

                augs_kwargs = {
                    a: args.aug[a] for a in aug_funcs
                }  # ex: {"pitch": {"min_shift": 0, "max_shift": 1}}

                aug[tuple(group_augs_splitted)] = AudioAug(
                    augs=augs_kwargs,
                    prob=args.aug.prob,
                    sample_rate=16000,
                    x_size=20480,
                )

    if args.data.dataset == 'voxceleb2':
        train_data = VoxcelebDataset(args.data.train_path, aug=aug, mode='train')
        val_data = VoxcelebDataset(args.data.train_path, aug=None, mode='val')
    elif args.data.dataset == 'StackedLibriSpeech':
        train_data = StackedLibriSpeechOverlap(args.data.train_path, aug=aug)
        val_data = LibriSpeech(args.data.val_path, aug=None)
    # defining the data and dataloaders
    elif args.data.data_mode == "non-overlap":
        train_data = LibriSpeech(data_path=args.data.train_path, aug=aug)
        val_data = LibriSpeech(args.data.val_path, aug=None)
    else:
        train_data = LibriSpeechOverlap(
            root=args.data.train_path,
            url=args.data.url,
            folder_in_archive="LibriSpeech",
            aug=aug,
        )
        val_data = LibriSpeech(data_path=args.data.val_path, aug=None)

    train_sampler = BatchSampler(
        train_data,
        mode=args.sample.sampler_type,
        batch_size=args.model_params.bs * args.model_params.gpus,
    )
    val_sampler = BatchSampler(
        val_data,
        mode=args.sample.sampler_type,
        batch_size=args.model_params.bs * args.model_params.gpus,
        deterministic=True,
    )

    train_loader = DataLoader(train_data, batch_sampler=train_sampler, num_workers=12)
    val_loader = DataLoader(val_data, batch_sampler=val_sampler, num_workers=12)
    # training

    MyModelCheckpoint = ModelCheckpoint(
        dirpath=os.path.join(
            args.output.ckpt_root, f"{args.model_name}_{args.aug.name}"
        ),
        filename="cpc_{epoch}_{val_avg_acc:.3f}",
        monitor="val_loss",
        mode="min",
        save_top_k=1,
    )

    MyEarlyStopping = EarlyStopping(
        monitor="val_loss",
        mode="min",
        patience=args.model_params.patience,
        verbose=True,
    )

    tb_logger = pl_loggers.TensorBoardLogger(
        save_dir=os.path.join(
            args.output.log_root, f"{args.model_name}_{args.aug.name}"
        ),
        name="",
    )

    trainer = pl.Trainer(
        max_epochs=args.model_params.max_epochs,
        accelerator="gpu",
        devices=args.model_params.gpus,
        callbacks=[MyEarlyStopping, MyModelCheckpoint],
        log_every_n_steps=1,
        logger=tb_logger,
        val_check_interval=args.val_check_interval,
        gradient_clip_val=2,  # clipping grads by norm
        precision=16,
        strategy="dp",
    )

    trainer.fit(pl_model, train_loader, val_loader)

    # saving config
    with open(
        os.path.join(args.output.log_root, f"{args.model_name}_{args.aug.name}", "config.yaml"), "w"
    ) as f:
        print("Saving config")
        f.write(OmegaConf.to_yaml(args))


if __name__ == "__main__":
    train_model()

# def create_parser():
#     parser = argparse.ArgumentParser(
#         description="Train the model with Contrastive Predicting Coding"
#     )
#     # training args
#     parser.add_argument(
#         "-i", "--train-path", type=str, help="Path to the folder with clean train data"
#     )
#     parser.add_argument(
#         "-v",
#         "--val-path",
#         type=str,
#         help="Path to the folder with clean validation data",
#     )
#     parser.add_argument(
#         "--checkpoints-path",
#         type=str,
#         help="Path to the folder where checkpoints will be saved",
#     )
#     parser.add_argument(
#         "--model-type",
#         type=str,
#         help=f"Model type to train. Available: {available_models.keys()}",
#     )
#     parser.add_argument(
#         "--model-name",
#         type=str,
#         help="Name of the model that will be used in saving ckpt and logs",
#     )
#     parser.add_argument(
#         "--logging-folder",
#         required=False,
#         type=str,
#         help="Folder for saving Tensorboard logs",
#     )
#     parser.add_argument(
#         "--sampler-type",
#         type=str,
#         help=f"Sampler type to use. Available: {available_samplers}",
#     )
#     parser.add_argument(
#         "--sampler-include-current",
#         type=int,
#         required=False,
#         default=0,
#         help=f"Whether to average embeddings over time dimension, 0 for False, 1 for True",
#     )
#     parser.add_argument(
#         "--max-epochs", type=int, default=100, help="Max number of epochs to train"
#     )
#     parser.add_argument(
#         "--patience",
#         type=int,
#         default=5,
#         help="Number of epochs to train after no improvement in validation loss",
#     )
#     parser.add_argument(
#         "--gpus", type=int, default=1, help="Number of gpus to use for training"
#     )
#     parser.add_argument("--seed", type=int, default=42, help="Random seed")
#     parser.add_argument("--bs", type=int, default=8, help="Batch size")
#     # model args
#     parser.add_argument(
#         "--emb-dim", type=int, default=512, help="Size of signal embeddings"
#     )
#     parser.add_argument(
#         "--context-dim", type=int, default=256, help="Size of context embeddings"
#     )
#     parser.add_argument(
#         "--K",
#         type=int,
#         default=12,
#         help="Number of timestamps to predict in the future",
#     )
#     parser.add_argument(
#         "--n-neg",
#         type=int,
#         default=128,
#         help="Number of negative samples per one positive example to use in loss calculations",
#     )
#     parser.add_argument(
#         "--n-pos",
#         type=int,
#         default=10,
#         help="Number of positive samples sampled from one sequence to use in loss calculations",
#     )
#     parser.add_argument(
#         "--encoder",
#         required=False,
#         default="ResnetEncoder",
#         type=str,
#         help="type of Encoder in CPC model",
#     )
#     parser.add_argument(
#         "--rnn",
#         required=False,
#         default="GRU",
#         type=str,
#         help="type of RNN in CPC model",
#     )
#     parser.add_argument(
#         "--decoder",
#         required=False,
#         default="Linear",
#         type=str,
#         help="type of decoders (predicting next timestamps) in CPC model",
#     )
#     parser.add_argument(
#         "--data-mode",
#         required=False,
#         default="non-overlap",
#         type=str,
#         help=f"Data mode to use for training. Available: {available_data_modes}",
#     )
#     return parser
