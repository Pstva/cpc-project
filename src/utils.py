import torch
import os
from math import ceil, floor
import torch.nn.functional as F
import numpy as np
import random
from torchaudio.datasets import LIBRISPEECH
from scipy import io
from pathlib import Path
from typing import Union


def set_seed(seed: int = 42) -> None:
    np.random.seed(seed)
    random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    # When running on the CuDNN backend, two further options must be set
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    # Set a fixed value for the hash seed
    os.environ["PYTHONHASHSEED"] = str(seed)


def config2args(config):
    args_line = []
    for k, v in config.items():
        args_line.append(str(k))
        args_line.append(str(v))
    return args_line


def get_audio_samples(
    sig: torch.tensor, window_length: int = 20480, pad_last: bool = True
) -> torch.tensor:
    """
    Function for getting samples from one audio with fixed window size.

    :param sig: torch.tensor for audio signal with shape [B, N], where B - length of the batch, N - length of the signals
    :param window_length: length of one sample
    :param pad_last: whether to pad last sample to window_length or to drop it if its size less then window_length
    :return: torch.tensor of shape [B, M, window_length], where B - length of a batch, M - number of samples
    """

    if pad_last:
        number_of_samples = ceil(sig.shape[1] / window_length)
        pad_len = number_of_samples * window_length - sig.shape[1]
        sig = F.pad(sig, (0, pad_len), "constant", 0)
    else:
        number_of_samples = floor(sig.shape[1] / window_length)
        sig = sig[:, : number_of_samples * window_length]
    sampled_windows = sig.view(-1, number_of_samples, window_length)
    return sampled_windows


def divide_librispeech_to_windows(
    root: Union[str, Path],
    url: str,
    folder_in_archieve: str,
    new_root: Union[str, Path],
) -> None:
    """
    :param root: Path to the directory where the dataset is found or downloaded.
    :param url: The URL to download the dataset from, or the type of the dataset to dowload.
    Allowed type values are "dev-clean", "dev-other", "test-clean", "test-other", "train-clean-100", "train-clean-360" and "train-other-500".
    (default: "train-clean-100")
    :param folder_in_archieve: The top-level directory of the dataset. (default: "LibriSpeech")
    :param new_root: Path to the directory where the new dataset will be saved.
    Params root, url and folder_in_archieve are the same as in torchvision.LIBRISPEECH dataset.
    All files are saved with names "{speaker_id}_{chapter_id}_{utterance_id}_{audio_id}_{window_id}.wav" where audio_id is just the number of
    audio and window_id is a number of window in audio. Speaker_id is the same as in LIBRISPEECH
    dataset (the name of the main folder).
    """
    data = LIBRISPEECH(root, url, folder_in_archieve)
    new_full_path = os.path.join(new_root, url)
    os.mkdir(new_full_path)
    for i in range(len(data)):
        # getting audio and its metadata
        sig_info = data[i]
        sig, sr, _, speaker_id, chapter_id, utterance_id = sig_info
        # sampling windows of size 20480, saving them
        sig_windows = get_audio_samples(sig.view(1, -1))
        for j in range(sig_windows.shape[1]):
            window = sig_windows[:, j, :].squeeze().numpy()
            # speakerid_chapter_id_utterance_id_seqid_windowid.wav
            filename = f"{speaker_id}_{chapter_id}_{utterance_id}_{i}_{j}.wav"
            full_path = os.path.join(new_full_path, filename)
            io.wavfile.write(full_path, sr, window)


def split_test_librispeech(
    root, url, folder_in_archieve, folder_to_save, train_prop=0.7
):
    np.random.seed(10)
    data = LIBRISPEECH(root, url, folder_in_archieve)
    all_speech_ids = []
    for x in data:
        _, _, _, speaker_id, chapter_id, utterance_id = x
        all_speech_ids.append(f"{speaker_id}-{chapter_id}-{utterance_id:04d}")

    np.random.shuffle(all_speech_ids)
    train_size = int(len(all_speech_ids) * train_prop)
    train_set = all_speech_ids[:train_size]
    test_set = all_speech_ids[train_size:]

    print(f"Train size: {len(train_set)}")
    print(f"Test size: {len(test_set)}")

    with open(os.path.join(folder_to_save, "train_split.txt"), "w") as f:
        for el in train_set:
            f.write(el)
            f.write("\n")

    with open(os.path.join(folder_to_save, "test_split.txt"), "w") as f:
        for el in test_set:
            f.write(el)
            f.write("\n")


if __name__ == "__main__":
    split_test_librispeech(
        "../data/test-clean",
        "test-clean",
        "LibriSpeech",
        "../data/for_classification/test_clean_split",
        train_prop=0.7,
    )


# if __name__ == "__main__":
#     divide_librispeech_to_windows(
#         "../data/train-clean-100",
#         "train-clean-100",
#         "LibriSpeech",
#         "../data/data_sampled/",
#     )
#     divide_librispeech_to_windows(
#         "../data/dev-clean", "dev-clean", "LibriSpeech", "../data/data_sampled/"
#     )
#     divide_librispeech_to_windows(
#         "../data/test-clean", "test-clean", "LibriSpeech", "../data/data_sampled/"
#     )

#     divide_librispeech_to_windows(
#         "../data/dev-other", "dev-other", "LibriSpeech", "../data/data_sampled/"
#     )
#     divide_librispeech_to_windows(
#         "../data/test-other", "test-other", "LibriSpeech", "../data/data_sampled/"
#     )
