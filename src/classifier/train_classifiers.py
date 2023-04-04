from .models import ClassifierModel
from .data import SpeakerClassDataset, PhonemeClassDataset
from .voxceleb import VoxCelebDataset
import torch
import pytorch_lightning as pl
from pytorch_lightning.callbacks.early_stopping import EarlyStopping
from pytorch_lightning.callbacks import ModelCheckpoint
from ..utils import set_seed
from pytorch_lightning import loggers as pl_loggers
from torch.utils.data import DataLoader
import hydra
from omegaconf import DictConfig, OmegaConf
import os


available_modes = {
    "mfcc",
    "cpc-random",
    "cpc-pretrained",
    "cpc-fully",
    "cpc-facebook",
    "wav2vec2",
    "hubert",
}
available_tasks = {"speaker", "phone"}
available_avg_modes = {"not_avg": 0, "avg": 1, "avg_pred": 2}  # only for speaker task


@hydra.main(
    version_base=None, config_path="../../conf/classifiers", config_name="config"
)
def train_model(args: DictConfig):
    # fixing seed
    set_seed(args.train_params.seed)
    # defining the model
    assert (
        args.features.features_mode in available_modes
    ), f"features-mode {args.features.features_mode} not in available modes, can be one of {available_modes}"
    assert (
        args.task.task in available_tasks
    ), f"task {args.task.task} not in available tasks, can be one of {available_tasks}"

    assert (
        args.task.avg_mode in available_avg_modes
    ), f"average mode {args.task.avg_mode} not in available tasks, can be one of {available_avg_modes}"

    assert (
        args.classifier.layers > 0
    ), f"The number of linear layers should be more than 1, {args.classifier.layers} was given"

    if args.features.features_mode[:3] == "cpc":
        assert args.emb_mode is not None

    if args.data.name == "librispeech":
        if args.task.task == "speaker":
            out_dim = args.data.speaker_out_dim
            data = SpeakerClassDataset(
                data_path=args.data.train_path, split_path=args.data.train_split_path
            )
            test_data = SpeakerClassDataset(
                data_path=args.data.train_path,
                split_path=args.data.test_split_path,
                speaker2num=data.speaker2num,
            )
        else:
            out_dim = args.data.phone_out_dim
            data = PhonemeClassDataset(
                data_path=args.data.train_path,
                split_path=args.data.train_split_path,
                converted_aligned_phones_path=args.data.aligned_phones,
            )
            test_data = PhonemeClassDataset(
                data_path=args.data.train_path,
                split_path=args.data.test_split_path,
                converted_aligned_phones_path=args.data.aligned_phones,
            )

        train_data, val_data = torch.utils.data.random_split(
            data, [0.7, 0.3], generator=torch.Generator().manual_seed(42)
        )

    elif args.data.name == "voxceleb":
        out_dim = args.data.speaker_out_dim
        train_data = VoxCelebDataset(
            data_path=args.data.path, subset="train", speaker_num=out_dim
        )
        val_data = VoxCelebDataset(
            data_path=args.data.path, subset="dev", speaker_num=out_dim
        )
        test_data = VoxCelebDataset(
            data_path=args.data.path, subset="test", speaker_num=out_dim
        )

    in_dim = args.train_params.in_dim
    if (
        args.features.features_mode == "wav2vec2"
        or args.features.features_mode == "hubert"
    ):
        in_dim = 768
    elif args.features.features_mode == "cpc-facebook" or args.task.task == "mfcc":
        pass
    elif args.emb_mode.mode == "z":
        in_dim = 512

    pl_model = ClassifierModel(
        feature_mode=args.features.features_mode,
        task=args.task.task,
        in_dim=in_dim,
        out_dim=out_dim,
        class_lr=args.train_params.class_model_lr,
        cpc_ckpt_path=(
            args.cpc_ckpt.model_ckpt
            if args.features.features_mode != "cpc-facebook"
            else args.features.model_ckpt
        ),
        classifier_layers_num=args.classifier.layers,
        emb_mode=args.emb_mode.mode,
        encoder=args.cpc.encoder,
        rnn=args.cpc.rnn,
        decoder=args.cpc.decoder,
        avg_mode=args.task.avg_mode,
        normalize_cpc=bool(args.train_params.normalize_cpc),
    )

    # defining the dataloaders
    train_loader = DataLoader(
        train_data,
        batch_size=args.train_params.bs,
        num_workers=12,
        shuffle=(True if args.data.name == "voxceleb" else False),
    )
    val_loader = DataLoader(val_data, batch_size=args.train_params.bs, num_workers=12)

    # training
    if args.cpc_ckpt.model_name:
        save_file = f"{args.cpc_ckpt.model_name}_{args.features.features_mode}_{args.task.task}_layers={args.classifier.layers}_emb={args.emb_mode.mode}_avg={available_avg_modes[args.task.avg_mode]}"
    else:
        save_file = f"{args.features.features_mode}_{args.task.task}_layers={args.classifier.layers}_emb={args.emb_mode.mode}_avg={available_avg_modes[args.task.avg_mode]}"
    model_ckpt_file = save_file + "_{epoch}_{val_acc:.3f}"

    ckpt_root = os.path.join(args.ckpt_root, args.data.name, args.output.extra_path)
    log_root = os.path.join(args.log_root, args.data.name, args.output.extra_path)

    MyModelCheckpoint = ModelCheckpoint(
        dirpath=ckpt_root,
        filename=model_ckpt_file,
        monitor="val_acc",
        mode="max",
        save_top_k=1,
    )

    MyEarlyStopping = EarlyStopping(
        monitor="val_acc", mode="max", patience=args.train_params.patience, verbose=True
    )

    tb_logger = pl_loggers.TensorBoardLogger(
        save_dir=log_root, version=save_file, name=""
    )

    trainer = pl.Trainer(
        max_epochs=args.train_params.max_epochs,
        accelerator="gpu",
        devices=args.train_params.gpus,
        callbacks=[MyEarlyStopping, MyModelCheckpoint],
        log_every_n_steps=1,
        logger=tb_logger,
        gradient_clip_val=2,
    )

    trainer.fit(pl_model, train_loader, val_loader)

    # eval on test data
    test_loader = DataLoader(test_data, batch_size=args.train_params.bs, num_workers=12)
    trainer.test(ckpt_path="best", dataloaders=test_loader)

    # saving config
    with open(os.path.join(log_root, save_file, "config.yaml"), "w") as f:
        print("Saving config")
        f.write(OmegaConf.to_yaml(args))


if __name__ == "__main__":
    train_model()


#


# def create_parser():
#     parser = argparse.ArgumentParser(
#         description="Train the model with Contrastive Predicting Coding"
#     )
#     # training args
#     parser.add_argument(
#         "-i", "--train-path", type=str, help="Path to the folder with clean train data"
#     )
#     parser.add_argument(
#         "--train-split-path", type=str, help="Path to the txt file with train data ids"
#     )
#     parser.add_argument(
#         "--test-split-path", type=str, help="Path to the txt file with val data ids"
#     )
#     parser.add_argument(
#         "--aligned-phones",
#         type=str,
#         required=False,
#         help="Path to the txt file with converted aligned phones"
#         "(for phone classification)",
#     )
#     parser.add_argument(
#         "--checkpoints-path",
#         type=str,
#         help="Path to the folder where checkpoints will be saved",
#     )
#     parser.add_argument(
#         "--logging-folder",
#         required=False,
#         type=str,
#         help="Folder for saving Tensorboard logs",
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
#     parser.add_argument("--bs", type=int, default=64, help="Batch size")
#     parser.add_argument(
#         "--features-mode",
#         type=str,
#         default="cpc-pretrained",
#         help=f"Method for obtaining  features form audio, available: {available_modes}",
#     )
#     parser.add_argument(
#         "--task",
#         type=str,
#         default="speaker",
#         help=f"Classification task: {available_tasks}",
#     )
#     parser.add_argument(
#         "--cpc-checkpoint-path",
#         type=str,
#         required=False,
#         help="Path to CPC model checkpoint",
#     )
#     parser.add_argument(
#         "--class-model-lr",
#         type=float,
#         default=2e-4,
#         help="Learning rate fot optimizing parameters of the classification model",
#     )
#     parser.add_argument(
#         "--classifier-layers",
#         type=int,
#         default=1,
#         help=f"The number of Linear layers in the classifier head",
#     )
#     parser.add_argument(
#         "--emb-mode",
#         type=str,
#         required=False,
#         default=None,
#         help=f"Method of obtaining features for CPC, one of [c_mean, z_mean, c_last] for speaker classification and [c, z] for phone",
#     )
#     parser.add_argument(
#         "--avg-over-time",
#         type=int,
#         required=False,
#         default=1,
#         help=f"Whether to average embeddings over time dimension, 0 for False, 1 for True",
#     )
#     parser.add_argument(
#         "--normalize-cpc",
#         type=int,
#         required=False,
#         default=1,
#         help=f"Whether to normalize cpc embeddings, 0 for False, 1 for True",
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

#     return parser
