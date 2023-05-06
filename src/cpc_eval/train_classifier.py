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
            data = PhoneLibriDataset(
                data_path = args.data.root_path,
                split_path = args.data.train_split_path,
                converted_aligned_phones_path = args.data.aligned_phones_path
            )

            test_data = PhoneLibriDataset(
                data_path = args.data.root_path,
                split_path = args.data.test_split_path,
                converted_aligned_phones_path = args.data.aligned_phones_path
            )

        train_data, val_data = torch.utils.data.random_split(
            data, [0.7, 0.3], generator=torch.Generator().manual_seed(42)
        )

    #  voxceleb, voxceleb_40
    elif args.data.name.startswith("voxceleb"):
        from .data import VoxcelebDataset
        train_data = VoxcelebDataset(root=args.data.root_path,
                                     subset="train",
                                     sample_rate=args.data.sample_rate,
                                     max_size=args.data.max_size_seq,
                                     meta_url=args.data.meta_url)
        val_data = VoxcelebDataset(root=args.data.root_path,
                                     subset="dev",
                                     sample_rate=args.data.sample_rate,
                                     max_size=args.data.max_size_seq,
                                     meta_url=args.data.meta_url)
        test_data = VoxcelebDataset(root=args.data.root_path,
                                     subset="test",
                                     sample_rate=args.data.sample_rate,
                                     max_size=args.data.max_size_seq,
                                     meta_url=args.data.meta_url)

    # shal
    elif args.data.name == "shal":
        from .data import SHALDataset
        train_data = SHALDataset(root=args.data.root_path,
                                     subset="train",
                                     sample_rate=args.data.sample_rate,
                                     max_size=args.data.max_size_seq)
        val_data = SHALDataset(root=args.data.root_path,
                                     subset="val",
                                     sample_rate=args.data.sample_rate,
                                     max_size=args.data.max_size_seq)
        test_data = SHALDataset(root=args.data.root_path,
                                     subset="test",
                                     sample_rate=args.data.sample_rate,
                                     max_size=args.data.max_size_seq)

    # speechcommands1, speechcommands2
    elif args.data.name == 'speechcommands1' or args.data.name == 'speechcommands2':
        from .data import SpeechCommandsDataset
        train_data = SpeechCommandsDataset(root=args.data.root_path,
                                     subset="train",
                                     val_split_files=args.data.val_split_files,
                                     test_split_files=args.data.test_split_files,
                                     sample_rate=args.data.sample_rate,
                                     max_size=args.data.max_size_seq)
        val_data = SpeechCommandsDataset(root=args.data.root_path,
                                     subset="val",
                                     val_split_files=args.data.val_split_files,
                                     test_split_files=args.data.test_split_files,
                                     sample_rate=args.data.sample_rate,
                                     max_size=args.data.max_size_seq)
        test_data = SpeechCommandsDataset(root=args.data.root_path,
                                     subset="test",
                                     val_split_files=args.data.val_split_files,
                                     test_split_files=args.data.test_split_files,
                                     sample_rate=args.data.sample_rate,
                                     max_size=args.data.max_size_seq)
    
    elif args.data.name.startswith("samromur"):
        assert args.data.name in ["samromur_children", "samromur_gender"]
        from .data import SamromurDataset
        train_data = SamromurDataset(
            root=args.data.root_path,
            subset="train",
            metadata_path=args.data.metadata_path,
            sample_rate=args.data.sample_rate,
            max_size=args.data.max_size_seq,
            class_task=args.data.class_task
        )

        val_data = SamromurDataset(
            root=args.data.root_path,
            subset="val",
            metadata_path=args.data.metadata_path,
            sample_rate=args.data.sample_rate,
            max_size=args.data.max_size_seq,
            class_task=args.data.class_task
        )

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

    
    # identifying input and output dimensionality according to the feature extractor model
    out_dim = args.data.out_dim
    in_dim = args.train_params.in_dim
    if (
        args.features.features_mode == "wav2vec2"
        or args.features.features_mode == "hubert"
    ):
        in_dim = 768
    elif args.features.features_mode == "cpc-facebook" or args.task.task == "mfcc" or "transformer" in args.cpc_ckpt.model_name:
        pass
    elif args.emb_mode.mode == "z":
        in_dim = 512

    # defining the dataloaders
    train_loader = DataLoader(
        train_data,
        batch_size=args.train_params.bs,
        num_workers=12,
        shuffle=True,
    )
    val_loader = DataLoader(
        val_data, 
        batch_size=args.train_params.bs, 
        num_workers=12
    )

    # init Pytorch-lightning model
    if args.task.task == "speaker":
        pl_model = SeqClassificationModel(
                feature_mode=args.features.features_mode,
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
                normalize_cpc=bool(args.train_params.normalize_cpc),
                class_unit_length=args.train_params.class_unit_length
            )
    else:
        pl_model = PhonemeClassificationModel(
                feature_mode=args.features.features_mode,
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
                normalize_cpc=bool(args.train_params.normalize_cpc),
        )


    # init log and ckpt paths, define path for saving results
    if args.cpc_ckpt.model_name:
        save_file = f"{args.cpc_ckpt.model_name}_{args.features.features_mode}_{args.task.task}_layers={args.classifier.layers}_emb={args.emb_mode.mode}_normalize={args.train_params.normalize_cpc}_lr={args.train_params.class_model_lr}"
    else:
        save_file = f"{args.features.features_mode}_{args.task.task}_layers={args.classifier.layers}_emb={args.emb_mode.mode}_normalize={args.train_params.normalize_cpc}_lr={args.train_params.class_model_lr}"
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

    # training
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
