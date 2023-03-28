import os
import torch
from torch import nn
from torch.utils.data import Dataset
from scipy import io
from typing import Union
from pathlib import Path
import numpy as np


class SpeakerClassDataset(Dataset):
    def __init__(
        self,
        data_path: Union[str, Path],
        split_path: Union[str, Path],
        speaker2num: dict[int, int] = None,
    ) -> None:
        """
        :param data_path: path to the folder with wav files
        :param split_path: path to the txt file with audio ids that will be used
        :param speaker2num: dictionary, where key is the original speaker_id, value - new speaker_id for training
        """
        self.root = data_path
        all_window_paths = os.listdir(data_path)
        with open(split_path, "r") as f:
            split_files = set([line.strip() for line in f])
        self.window_paths = [
            x
            for x in all_window_paths
            if "-".join(
                [x.split("_")[0], x.split("_")[1], f"{int(x.split('_')[2]):04d}"]
            )
            in split_files
        ]
        self.speaker_ids = [int(x.split("_")[0]) for x in self.window_paths]
        if speaker2num is None:
            speaker2num = {k: v for v, k in enumerate(set(self.speaker_ids))}
        self.speaker2num = speaker2num

    def __len__(self) -> int:
        return len(self.window_paths)

    def __getitem__(self, item: int) -> tuple[torch.tensor, torch.tensor]:
        _, sig = io.wavfile.read(os.path.join(self.root, self.window_paths[item]))
        sig = torch.from_numpy(sig).view(1, -1)
        speaker_id = self.speaker2num[self.speaker_ids[item]]
        y = torch.tensor(speaker_id, dtype=torch.long)
        return sig, y


def read_converted_aligned_phones(
    txt_path: Union[str, Path]
) -> dict[tuple[str, str, str], list[int]]:
    """
    :param txt_path: path to the txt file with converted aligned phones with Kaldi
    :return: dictionary with audio id (speaker_id-chapter_id-utterance_id) as key and list of phoneme labels as value
    """
    aligned_dict = {}
    with open(txt_path, "r") as f:
        for line in f:
            line_splitted = line.split()
            audio_id, phonemes = line_splitted[0], list(map(int, line_splitted[1:]))
            speaker_id, chapter_id, utterance_id = audio_id.split("-")
            phonemes = list(map(int, phonemes))
            aligned_dict[(speaker_id, chapter_id, str(int(utterance_id)))] = phonemes
    return aligned_dict


class PhonemeClassDataset(Dataset):
    def __init__(
        self,
        data_path: Union[str, Path],
        split_path: Union[str, Path],
        converted_aligned_phones_path: Union[str, Path],
    ):
        """
        :param data_path: path to the folder with wav files
        :param split_path: path to the txt file with audio ids that will be used
        :param converted_aligned_phones_path: path to the txt file with converted aligned phones with Kaldi
        """
        self.root = data_path
        all_window_paths = os.listdir(data_path)

        with open(split_path, "r") as f:
            split_files = set([line.strip() for line in f])
        self.window_paths = [
            x
            for x in all_window_paths
            if "-".join(
                [x.split("_")[0], x.split("_")[1], f"{int(x.split('_')[2]):04d}"]
            )
            in split_files
        ]
        self.converted_aligned_phones = read_converted_aligned_phones(
            converted_aligned_phones_path
        )

    def __len__(self) -> int:
        return len(self.window_paths)

    def __getitem__(self, item: int) -> tuple[torch.tensor, torch.tensor, torch.tensor]:
        audio_path = self.window_paths[item]
        _, sig = io.wavfile.read(os.path.join(self.root, audio_path))
        sig = torch.from_numpy(sig).view(1, -1)

        # speakerid_chapter_id_utterance_id_seqid_windowid.wav - name of the file
        speaker_id, chapter_id, utterance_id, seq_id, win_id = audio_path[:-4].split(
            "_"
        )
        y = self.converted_aligned_phones[(speaker_id, chapter_id, utterance_id)][
            int(win_id) * 128 : (int(win_id) + 1) * 128
        ]
        y = torch.from_numpy(np.array(y)).type(torch.long)
        mask = torch.zeros((128,)).type(torch.bool)
        mask[: y.shape[0]] = 1
        if y.shape[0] < 128:
            y = nn.functional.pad(y, (0, 128 - y.shape[0]))
        return sig, y, mask
