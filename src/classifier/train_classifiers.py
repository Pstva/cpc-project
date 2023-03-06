from .models import ClassifierModel
from .data import SpeakerClassDataset, PhonemeClassDataset
import torch
import pytorch_lightning as pl
from pytorch_lightning.callbacks.early_stopping import EarlyStopping
from pytorch_lightning.callbacks import ModelCheckpoint
from ..utils import set_seed
from pytorch_lightning import loggers as pl_loggers
import argparse
from torch.utils.data import DataLoader
from distutils.util import strtobool


available_modes = {"mfcc", "cpc-random", "cpc-pretrained", "cpc-fully", 'cpc-facebook'}
available_tasks = {"speaker", "phone"}


def train_model(args):
    # fixing seed
    set_seed(args.seed)
    # defining the model
    assert (
        args.features_mode in available_modes
    ), f"features-mode {args.features_mode} not in available modes, can be one of {available_modes}"
    assert (
        args.task in available_tasks
    ), f"task {args.task} not in available tasks, can be one of {available_tasks}"

    assert (
        args.classifier_layers > 0
    ), f"The number of linear layers should be more than 1, {args.classifier_layers} was given"

    if args.features_mode[:3] == "cpc":
        assert args.emb_mode is not None

    if args.task == "speaker":
        out_dim = 251
        data = SpeakerClassDataset(
            data_path=args.train_path, split_path=args.train_split_path
        )
        test_data = SpeakerClassDataset(
            data_path=args.train_path,
            split_path=args.test_split_path,
            speaker2num=data.speaker2num,
        )
    else:
        out_dim = 41
        data = PhonemeClassDataset(
            data_path=args.train_path,
            split_path=args.train_split_path,
            converted_aligned_phones_path=args.aligned_phones,
        )
        test_data = PhonemeClassDataset(
            data_path=args.train_path,
            split_path=args.test_split_path,
            converted_aligned_phones_path=args.aligned_phones,
        )

    if args.emb_mode == 'c' or args.features_mode == 'cpc-facebook' or args.task == 'mfcc':
        in_dim = 256
    elif args.emb_mode == 'z':
        in_dim = 512

    pl_model = ClassifierModel(
        feature_mode=args.features_mode,
        task=args.task,
        in_dim=in_dim,
        out_dim=out_dim,
        class_lr=args.class_model_lr,
        cpc_ckpt_path=args.cpc_checkpoint_path,
        classifier_layers_num=args.classifier_layers,
        emb_mode=args.emb_mode,
        encoder=args.encoder,
        rnn=args.rnn,
        decoder=args.decoder,
        avg_over_time=bool(args.avg_over_time),
        normalize_cpc=bool(args.normalize_cpc)
    )

    train_data, val_data = torch.utils.data.random_split(
        data, [0.7, 0.3], generator=torch.Generator().manual_seed(42)
    )

    # defining the dataloaders
    train_loader = DataLoader(train_data, batch_size=args.bs, num_workers=12)
    val_loader = DataLoader(val_data, batch_size=args.bs, num_workers=12)

    # training
    # task, feature_mode, lr, class_layers
    model_ckpt_file = (
        f"{args.features_mode}_{args.task}_lr={args.class_model_lr}_layers={args.classifier_layers}"
        + "_{epoch}_{val_acc:.3f}"
    )
    MyModelCheckpoint = ModelCheckpoint(
        dirpath=args.checkpoints_path,
        filename=model_ckpt_file,
        monitor="val_acc",
        mode="max",
        save_top_k=1,
    )

    MyEarlyStopping = EarlyStopping(
        monitor="val_acc", mode="max", patience=args.patience, verbose=True
    )

    tb_logger = None
    if args.logging_folder is not None:
        tb_logger = pl_loggers.TensorBoardLogger(
            save_dir=args.logging_folder,
            version=f"{args.task}_{args.features_mode}_lr={args.class_model_lr}_layers={args.classifier_layers}",
        )

    trainer = pl.Trainer(
        max_epochs=args.max_epochs,
        accelerator="gpu",
        devices=args.gpus,
        callbacks=[MyEarlyStopping, MyModelCheckpoint],
        log_every_n_steps=1,
        logger=tb_logger,
        gradient_clip_val=2,
    )

    trainer.fit(pl_model, train_loader, val_loader)
    # eval on test data
    test_loader = DataLoader(test_data, batch_size=args.bs, num_workers=12)
    trainer.test(ckpt_path="best", dataloaders=test_loader)


def create_parser():
    parser = argparse.ArgumentParser(
        description="Train the model with Contrastive Predicting Coding"
    )
    # training args
    parser.add_argument(
        "-i", "--train-path", type=str, help="Path to the folder with clean train data"
    )
    parser.add_argument(
        "--train-split-path", type=str, help="Path to the txt file with train data ids"
    )
    parser.add_argument(
        "--test-split-path", type=str, help="Path to the txt file with val data ids"
    )
    parser.add_argument(
        "--aligned-phones",
        type=str,
        required=False,
        help="Path to the txt file with converted aligned phones"
        "(for phone classification)",
    )
    parser.add_argument(
        "--checkpoints-path",
        type=str,
        help="Path to the folder where checkpoints will be saved",
    )
    parser.add_argument(
        "--logging-folder",
        required=False,
        type=str,
        help="Folder for saving Tensorboard logs",
    )
    parser.add_argument(
        "--max-epochs", type=int, default=100, help="Max number of epochs to train"
    )
    parser.add_argument(
        "--patience",
        type=int,
        default=5,
        help="Number of epochs to train after no improvement in validation loss",
    )
    parser.add_argument(
        "--gpus", type=int, default=1, help="Number of gpus to use for training"
    )
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    parser.add_argument("--bs", type=int, default=64, help="Batch size")
    parser.add_argument(
        "--features-mode",
        type=str,
        default="cpc-pretrained",
        help=f"Method for obtaining  features form audio, available: {available_modes}",
    )
    parser.add_argument(
        "--task",
        type=str,
        default="speaker",
        help=f"Classification task: {available_tasks}",
    )
    parser.add_argument(
        "--cpc-checkpoint-path",
        type=str,
        required=False,
        help="Path to CPC model checkpoint",
    )
    parser.add_argument(
        "--class-model-lr",
        type=float,
        default=2e-4,
        help="Learning rate fot optimizing parameters of the classification model",
    )
    parser.add_argument(
        "--classifier-layers",
        type=int,
        default=1,
        help=f"The number of Linear layers in the classifier head",
    )
    parser.add_argument(
        "--emb-mode",
        type=str,
        required=False,
        default=None,
        help=f"Method of obtaining features for CPC, one of [c_mean, z_mean, c_last] for speaker classification and [c, z] for phone",
    )
    parser.add_argument(
        "--avg-over-time",
        type=int,
        required=False,
        default=1,
        help=f"Whether to average embeddings over time dimension, 0 for False, 1 for True",
    )
    parser.add_argument(
        "--normalize-cpc",
        type=int,
        required=False,
        default=1,
        help=f"Whether to normalize cpc embeddings, 0 for False, 1 for True",
    )

    parser.add_argument(
        "--encoder",
        required=False,
        default="ResnetEncoder",
        type=str,
        help="type of Encoder in CPC model",
    )
    parser.add_argument(
        "--rnn",
        required=False,
        default="GRU",
        type=str,
        help="type of RNN in CPC model",
    )
    parser.add_argument(
        "--decoder",
        required=False,
        default="Linear",
        type=str,
        help="type of decoders (predicting next timestamps) in CPC model",
    )

    return parser



if __name__ == "__main__":
    parser = create_parser()
    args = parser.parse_args()
    train_model(args)
