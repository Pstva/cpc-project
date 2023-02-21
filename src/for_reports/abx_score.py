from ..utils import get_audio_samples
from torchaudio.datasets import LIBRISPEECH
from torchaudio.transforms import MFCC
import os
import numpy as np
from typing import Union
from pathlib import Path
from torch import nn
from torch.nn import functional as F
import shutil
from collections.abc import Iterable


def create_cpc_librilight_data(data_path: Union[str, Path],
                               split: str,
                               new_folder: Union[str, Path],
                               cpc_model: nn.Module) -> None:
    """
    :param data_path: path to the LIBRISPEECH data
    :param split: split of the data, one of [train-clean-100, dev-clean, dev-other, test-clean, test-other]
    :param new_folder: folder where .npy features for all audio windows will be saved
    :param cpc_model: CPC model

    Creates features for audios with the given CPC model for evaluating it with the ABX-score on Libri-light
    """
    cpc_model.eval()
    dataset = LIBRISPEECH(data_path, split, "LibriSpeech")
    if os.path.exists(new_folder):
        shutil.rmtree(new_folder)
    os.mkdir(new_folder)
    for i in range(len(dataset)):
        sig, _, _, speaker_id, chapter_id, utterance_id = dataset[i]

        _, c_emb = cpc_model.model(sig.unsqueeze(1).to(cpc_model.device))
        c_emb = c_emb.reshape(-1, 256)
        c_emb = F.normalize(c_emb, dim=-1)
        c_emb = c_emb.cpu().detach().numpy()
        out_file = os.path.join(
            new_folder, f"{speaker_id}-{chapter_id}-{int(utterance_id):04d}.npy"
        )
        np.save(out_file, c_emb)


def create_mfcc_librilight_data(data_path: Union[str, Path],
                               split: str,
                               new_folder: Union[str, Path]):
    """
    :param data_path: path to the LIBRISPEECH data
    :param split: split of the data, one of [train-clean-100, dev-clean, dev-other, test-clean, test-other]
    :param new_folder: folder where .npy features for all audio windows will be saved

    Creates MFCC features for audios for evaluating it with the ABX-score on Libri-light
    """
    dataset = LIBRISPEECH(data_path, split, "LibriSpeech")
    if os.path.exists(new_folder):
        shutil.rmtree(new_folder)
    os.mkdir(new_folder)
    mfcc_transform = MFCC(
        n_mfcc=256, melkwargs={"n_mels": 256, "n_fft": 321}, sample_rate=16000
    )

    for i in range(len(dataset)):
        sig, _, _, speaker_id, chapter_id, utterance_id = dataset[i]
        # all_windows = get_audio_samples(sig, pad_last=True).transpose(0, 1)
        # total_windows = sig.shape[1] // 160
        # emb = mfcc_transform(all_windows.view(all_windows.size(0), -1)).transpose(1, 2).reshape(-1, 256)[:total_windows, :]
        emb = mfcc_transform(sig).reshape(-1, 256)
        out_file = os.path.join(
            new_folder, f"{speaker_id}-{chapter_id}-{int(utterance_id):04d}.npy"
        )
        np.save(out_file, emb)


def full_abx_eval_model(model: nn.Module,
                        data_root: Union[str, Path],
                        new_splits_root: Union[str, Path],
                        abx_data_path: Union[str, Path],
                        script_abx_path: Union[str, Path],
                        output_root: Union[str, Path],
                        splits: Iterable[str] = ('dev-clean', 'dev-other', 'test-clean', 'test-other')
                        ):
    """
    :param model: CPC model
    :param data_root: path to the folder where folders for splits are (that will be passes to LIBRISPEECH from torchaudio)
    :param new_splits_root: path to the folder where all features for this model for all splits will be saved
    :param abx_data_path: path to the folder where all data (files {split}.item) with phoneme info for splits are saved
    :param script_abx_path: script for evaluating abx-score
    :param output_root: folder for output logs
    :param splits: splits of data for evaluation (any combination of ['dev-clean', 'dev-other', 'test-clean', 'test-other'])

    Evaluate CPC model with ABX-score (on Libri-light) on all given splits.
    """
    if os.path.exists(output_root):
        shutil.rmtree(output_root)
    os.mkdir(output_root)
    for split in splits:
        print()
        print(split)
        print("------------------------")
        data_path = os.path.join(data_root, split)
        if not os.path.exists(new_splits_root):
            os.mkdir(new_splits_root)
        new_folder = os.path.join(new_splits_root, split)
        create_cpc_librilight_data(data_path, split, new_folder, model)
        abx_data_split_path = os.path.join(abx_data_path, f"{split}.item")

        output_folder = os.path.join(output_root, split)
        os.mkdir(output_folder)

        cmd = f"""python3 {script_abx_path} {new_folder} {abx_data_split_path} \
                --file_extension .npy \
                --feature_size 0.01 \
                --out {output_folder}
                """

        os.system(cmd)


def full_abx_eval_mfcc(
        data_root: Union[str, Path],
        new_splits_root: Union[str, Path],
        abx_data_path: Union[str, Path],
        script_abx_path: Union[str, Path],
        output_root: Union[str, Path],
        splits: Iterable[str] = ('dev-clean', 'dev-other', 'test-clean', 'test-other')
):
    """
    :param data_root: path to the folder where folders for splits are (that will be passes to LIBRISPEECH from torchaudio)
    :param new_splits_root: path to the folder where all features for this model for all splits will be saved
    :param abx_data_path: path to the folder where all data (files {split}.item) with phoneme info for splits are saved
    :param script_abx_path: script for evaluating abx-score
    :param output_root: folder for output logs
    :param splits: splits of data for evaluation (any combination of ['dev-clean', 'dev-other', 'test-clean', 'test-other'])

    Evaluate MFCC features with ABX-score (on Libri-light) on all given splits.
    """
    if os.path.exists(output_root):
        shutil.rmtree(output_root)
    os.mkdir(output_root)
    for split in splits:
        print()
        print(split)
        print("------------------------")
        data_path = os.path.join(data_root, split)
        if not os.path.exists(new_splits_root):
            os.mkdir(new_splits_root)
        new_folder = os.path.join(new_splits_root, split)
        create_mfcc_librilight_data(data_path, split, new_folder)
        abx_data_split_path = os.path.join(abx_data_path, f"{split}.item")

        output_folder = os.path.join(output_root, split)
        os.mkdir(output_folder)

        cmd = f"""python3 {script_abx_path} {new_folder} {abx_data_split_path} \
            --file_extension .npy \
            --feature_size 0.01 \
            --out {output_folder}
            """

        os.system(cmd)


def full_abx_eval_facebook(
        cpc_loader_path: Union[str, Path],
        cpc_save_path: Union[str, Path],
        script_abx_path: Union[str, Path],
        data_root: Union[str, Path],
        abx_data_path: Union[str, Path],
        output_root: Union[str, Path],
        data_size: str = '600h',
        splits: Iterable[str] = ('dev-clean', 'dev-other', 'test-clean', 'test-other')
):
    """
    :param cpc_loader_path: path to the libri-light sctipt for loading cpc model
    :param cpc_save_path: path where to save loaded libri-light cpc model
    :param script_abx_path: script for evaluating abx-score
    :param data_root: path to the folder where folders for splits are (that will be passes to LIBRISPEECH from torchaudio)
    :param abx_data_path: path to the folder where all data (files {split}.item) with phoneme info for splits are saved
    :param output_root: folder for output logs
    :param data_size: the size of the training data for CPC, one of ["600h", "6kh", "60kh"]
    :param splits: splits of data for evaluation (any combination of ['dev-clean', 'dev-other', 'test-clean', 'test-other'])

    Evaluate CPC model by Facebook with ABX-score (on Libri-light) on all given splits.
    """

    cmd = f"python3 {cpc_loader_path} {data_size} {cpc_save_path}"
    os.system(cmd)
    if os.path.exists(output_root):
        shutil.rmtree(output_root)
    os.mkdir(output_root)
    for split in splits:
        print()
        print(split)
        print("------------------------")
        data_path = os.path.join(data_root, split)
        abx_data_split_path = os.path.join(abx_data_path, f"{split}.item")

        output_folder = os.path.join(output_root, split)
        os.mkdir(output_folder)

        cmd = f"""python3 {script_abx_path} {data_path} {abx_data_split_path} \
            --file_extension .flac \
            --path_checkpoint {cpc_save_path} \
            --out {output_folder}
            """

        os.system(cmd)
