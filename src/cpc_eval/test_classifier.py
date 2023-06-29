# balanced_accuracy, f1_score

from .model import SeqClassificationModel, PhonemeClassificationModel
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
import glob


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


@hydra.main(
    version_base=None, config_path="../../conf/new_class", config_name="config"
)
def test_model(args: DictConfig):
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
        args.classifier.layers > 0
    ), f"The number of linear layers should be more than 1, {args.classifier.layers} was given"

    if args.features.features_mode[:3] == "cpc":
        assert args.emb_mode is not None


    #### init Dataset ###
    # one of [librispeech-test, librispeech-train, librispeech-train-phone, voxceleb, voxceleb_40, shal, speechcommands1, speechcommands2, samromur]

    # librispeech-test, librispeech-train, librispeech-train-phone,
    if args.data.name.startswith("librispeech"):
        
        if args.task.task == "speaker":
            from .data import SpeakerLibriDataset
            data = SpeakerLibriDataset(
                root = args.data.root_path,
                split_path = args.data.train_split_path,
                url = args.data.url,
                folder_in_archive = "LibriSpeech",
                max_size = args.data.max_size_seq,
                sample_rate = args.data.sample_rate,
                speaker2id = None,
            )

            test_data = SpeakerLibriDataset(
                root = args.data.root_path,
                split_path = args.data.test_split_path,
                url = args.data.url,
                folder_in_archive = "LibriSpeech",
                max_size = args.data.max_size_seq,
                sample_rate = args.data.sample_rate,
                speaker2id = data.speaker2id,
            )
            
        else:
            from .data import PhoneLibriDataset

            test_data = PhoneLibriDataset(
                data_path = args.data.root_path,
                split_path = args.data.test_split_path,
                converted_aligned_phones_path = args.data.aligned_phones_path
            )

    #  voxceleb, voxceleb_40
    elif args.data.name.startswith("voxceleb"):
        from .data import VoxcelebDataset

        test_data = VoxcelebDataset(root=args.data.root_path,
                                     subset="test",
                                     sample_rate=args.data.sample_rate,
                                     max_size=args.data.max_size_seq,
                                     meta_url=args.data.meta_url)

    # shal
    elif args.data.name == "shal":
        from .data import SHALDataset

        test_data = SHALDataset(root=args.data.root_path,
                                     subset="test",
                                     sample_rate=args.data.sample_rate,
                                     max_size=args.data.max_size_seq)

    # speechcommands1, speechcommands2
    elif args.data.name == 'speechcommands1' or args.data.name == 'speechcommands2':
        from .data import SpeechCommandsDataset

        test_data = SpeechCommandsDataset(root=args.data.root_path,
                                     subset="test",
                                     val_split_files=args.data.val_split_files,
                                     test_split_files=args.data.test_split_files,
                                     sample_rate=args.data.sample_rate,
                                     max_size=args.data.max_size_seq)
    
    elif args.data.name.startswith("samromur"):
        assert args.data.name in ["samromur_children", "samromur_gender"]
        from .data import SamromurDataset


        test_data = SamromurDataset(
            root=args.data.root_path,
            subset="val",
            metadata_path=args.data.metadata_path,
            sample_rate=args.data.sample_rate,
            max_size=args.data.max_size_seq,
            class_task=args.data.class_task
        )
    else:
        raise ValueError(f'unknown dataset for classification {args.data.name}')


    # init log and ckpt paths, define path for saving results
    if args.cpc_ckpt.model_name:
        save_file = f"{args.cpc_ckpt.model_name}_{args.features.features_mode}_{args.task.task}_layers={args.classifier.layers}_emb={args.emb_mode.mode}_normalize={args.train_params.normalize_cpc}_lr={args.train_params.class_model_lr}"
    else:
        save_file = f"{args.features.features_mode}_{args.task.task}_layers={args.classifier.layers}_emb={args.emb_mode.mode}_normalize={args.train_params.normalize_cpc}_lr={args.train_params.class_model_lr}"
    model_ckpt_file = save_file + "_{epoch}_{val_acc:.3f}"

    ckpt_root = os.path.join(args.ckpt_root, args.data.name, args.output.extra_path)
    log_root = os.path.join(args.log_root, args.data.name, args.output.extra_path)

    tb_logger = pl_loggers.TensorBoardLogger(
        save_dir=log_root, version=save_file, name=""
    )

    # training
    trainer = pl.Trainer(
        max_epochs=args.train_params.max_epochs,
        accelerator="gpu",
        devices=args.train_params.gpus,
        log_every_n_steps=1,
        logger=tb_logger,
        gradient_clip_val=2,
    )
   
    load_ckpt_path = glob.glob(f"{ckpt_root}/{save_file}*")[0]
    
    if args.task.task == "speaker":
        pl_model = SeqClassificationModel.load_from_checkpoint(load_ckpt_path)
    # eval on test data
    test_loader = DataLoader(test_data, batch_size=args.train_params.bs, num_workers=12)
    trainer.test(pl_model, dataloaders=test_loader)


if __name__ == "__main__":
    test_model()