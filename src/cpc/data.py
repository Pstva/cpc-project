import torch
import os
from torch.utils.data.sampler import Sampler
from torch.utils.data import Dataset, DataLoader
import numpy as np
from scipy import io
from pathlib import Path
from typing import Union
from copy import deepcopy
import torchaudio
import glob
from torch.nn import functional as F


def augment_sequence(
    sig: torch.tensor, augs: dict[tuple[str], callable]
) -> list[torch.tensor]:
    """
    :param sig: sequence for augmentation
    :param aug: dict with augmentation groups and augmentation function

    For example:

    {
        ("past", "future_pos") : some_aug_func1,
        ("future_neg") : some_aug_func2,
    }
    means that sequence  will be augmented with function "some_aug_func1" once and represent "past" and "future_pos" (the same sequence for both of them),
    and it will be augmented with "some_aug_func2" to obtain "future_neg" part

    Only [past, future_pos, future_neg] values can be in tuples that represents augmentation groups.
    Each of them should be in some tuple and can be only once.

    Returns list with signals for all the parts in the order: [past, future_pos, future_neg]
    """
    aug_parts = [None, None, None]
    for aug_group, aug_func in augs.items():
        if aug_func is None:
            aug_sig = sig
        else:
            aug_sig = aug_func(sig)
        for aug_part in aug_group:
            if aug_part == "past":
                assert (
                    aug_parts[0] is None
                ), "'past' part of sequence is repeated several times in augmentation groups"
                aug_parts[0] = aug_sig
            elif aug_part == "future_pos":
                assert (
                    aug_parts[1] is None
                ), "'future_pos' part of sequence is repeated several times in augmentation groups"
                aug_parts[1] = aug_sig
            elif aug_part == "future_neg":
                assert (
                    aug_parts[2] is None
                ), "'future_neg' part of sequence is repeated several times in augmentation groups"
                aug_parts[2] = aug_sig

    for aug in aug_parts:
        assert (
            aug is not None
        ), "Not all the parts [past, future_pos, future_neg] are found in augmentation groups"
    return aug_parts


class LibriSpeech(Dataset):
    def __init__(
        self, data_path: Union[str, Path], aug: dict[tuple[str], callable] = None
    ) -> None:
        """
        :param data_path: path to the folder with wav files
        :param aug: dict with augmentation groups and augmentation function, see augment_sequence function.
        """
        self.root = data_path
        self.window_paths = os.listdir(data_path)
        window_metadata = [
            os.path.splitext(os.path.basename(x))[0].split("_")
            for x in self.window_paths
        ]
        self.speaker_ids, _, _, self.seq_ids, self.window_ids = zip(*window_metadata)
        ids = [i for i in range(len(self.window_paths))]
        self.metadata = np.stack(
            [ids, self.speaker_ids, self.seq_ids, self.window_ids], axis=1
        ).astype(int)
        speakers = set(list(map(int, self.speaker_ids)))
        self.speaker2ids = {}
        for speaker in speakers:
            self.speaker2ids[speaker] = self.metadata[:, 0][
                self.metadata[:, 1] == speaker
            ]

        self.aug = aug

    def __len__(self) -> int:
        return len(self.window_paths)

    def __getitem__(self, item) -> torch.tensor:
        _, sig = io.wavfile.read(os.path.join(self.root, self.window_paths[item]))
        sig = torch.from_numpy(sig).view(1, -1)
        if self.aug is None:
            return sig, sig, sig

        past, future_pos, future_neg = augment_sequence(sig, self.aug)
        return past, future_pos, future_neg


class BatchSampler(Sampler):
    def __init__(
        self,
        dataset: LibriSpeech,
        batch_size: int,
        mode: str = "mixed-speaker",
        drop_last: bool = True,
        deterministic: bool = False,
    ) -> None:
        """
        :param dataset: LibriSpeech dataset
        :param batch_size: batch size
        :param mode: method for negative sampling - one of ['same-speaker', 'mixed-speaker', 'same-sequence']
        :param deterministic: if True, indices for positive and negative samples are derived deterministically for each epoch
        """
        super().__init__(data_source=dataset)
        self.dataset = dataset
        self.batch_size = batch_size
        self.mode = mode
        self.drop_last = drop_last
        self.deterministic = deterministic

    def __len__(self) -> int:
        return len(self.dataset) // self.batch_size

    def __iter__(self):
        if self.deterministic:
            rng = np.random.default_rng(seed=10)
        else:
            rng = np.random.default_rng()

        if self.mode == "mixed-speaker" or "same-sequence":
            # shuffle all indices
            permuted_ind = rng.permutation(len(self.dataset)).tolist()

            for i in range(0, len(permuted_ind), self.batch_size):
                yield (tuple(permuted_ind[i : i + self.batch_size]))

        elif self.mode == "same-speaker":
            offsets = {speaker: 0 for speaker in self.dataset.speaker2ids}
            speaker2ids = deepcopy(self.dataset.speaker2ids)
            # permute sequence indices in speakers
            for speaker, ids in speaker2ids.items():
                rng.shuffle(ids)
            # while there remain seq ids for some speaker that were not sampled
            speakers_remain = True
            while speakers_remain:
                speakers_remain = False
                for speaker, ids in speaker2ids.items():
                    # taking seq ids for some speaker with offset
                    offset = offsets[speaker]
                    if offset + self.batch_size < len(ids):
                        yield tuple(ids[offset : offset + self.batch_size].tolist())
                    # changing offset
                    offsets[speaker] += self.batch_size
                    # checking whether there are enough ids for next batch
                    if offsets[speaker] + self.batch_size < len(ids):
                        speakers_remain = True


################################################################
####### using different windows from the audio each time #######
################################################################


class LibriSpeechOverlap(torchaudio.datasets.LIBRISPEECH):
    """
    Expands the original LIBRISPEECH dataset from torchaudio for sampling random window from audios
    """

    def __init__(
        self,
        root: Union[str, Path],
        aug: dict[tuple[str], callable],
        url: str = "train-clean-100",
        folder_in_archive: str = "LibriSpeech",
        window_length: int = 20480,
    ):
        """
        :param root: Path to the directory where the dataset is found or downloaded.
        :param aug: dict with augmentation groups and augmentation function, see augment_sequence function.
        if None, then no augmentations performed
        :param url: The URL to download the dataset from, or the type of the dataset to dowload. Allowed type values are "dev-clean", "dev-other", "test-clean", "test-other", "train-clean-100", "train-clean-360" and "train-other-500". (default: "train-clean-100")
        :param folder_in_archive: The top-level directory of the dataset.
        :param window_length: length of the window that will be sampled from the ith audio in __getitem__(i). Default: 20480

        """
        super().__init__(
            root=root, url=url, folder_in_archive=folder_in_archive, download=False
        )
        self.window_length = window_length
        # data for sampling
        self.speaker_ids = np.array([self.get_metadata(i)[3] for i in range(len(self))])
        speakers = set(list(map(int, self.speaker_ids)))
        self.speaker2ids = {}
        for speaker in speakers:
            self.speaker2ids[speaker] = np.nonzero(self.speaker_ids == speaker)

        self.aug = aug

    def sample_window(self, sig):
        if sig.shape[1] <= self.window_length:
            return F.pad(sig, (0, self.window_length - sig.shape[1]))
        # choose the timestamp from which we will take window of length 'self.window_length'
        ind = torch.randint(0, sig.shape[1] - self.window_length, size=(1,))
        # return the window starting at ind
        return sig[:, ind : ind + self.window_length]

    def get_libri_item(self, item):
        info = super().__getitem__(item)
        full_sig = info[0].reshape(1, -1)
        sig = self.sample_window(full_sig)
        return sig

    def __getitem__(self, item) -> torch.tensor:
        # getting sample of length 20480 from the audio
        sig = self.get_libri_item(item)
        if self.aug is None:
            return sig, sig, sig

        past, future_pos, future_neg = augment_sequence(sig, self.aug)
        return past, future_pos, future_neg


class StackedLibriSpeechOverlap(Dataset):
    """
    Expands the original LIBRISPEECH dataset from torchaudio for sampling random window from audios
    """

    def __init__(
        self,
        root: Union[str, Path], #train-960h with speaker subfolders
        aug: dict[tuple[str], callable],
        window_length: int = 20480,
    ):
        self.window_length = window_length
        # data for sampling
        self.root = root
        self.paths = []

        speakers = set(list(map(int, os.listdir(root))))
        self.speaker2ids = {}
        i = 0
        for speaker in speakers:
            speaker_flacs_paths = glob.glob(f"{os.path.join(root, str(speaker))}/*/*")
            self.paths.extend(speaker_flacs_paths)
            self.speaker2ids[speaker] = np.arange(i, i+len(speaker_flacs_paths))
            i += len(speaker_flacs_paths)

        self.aug = aug
        # self.check_audios()

        print(len(self))

    # def check_audios(self):
    #     self.errors = 0
    #     for path in self.paths:
    #         try: 
    #             _ = torchaudio.load(path)
    #         except RuntimeError:
    #             self.errors += 1
    #     print(self.errors)

    def __len__(self):
        return len(self.paths)

    def sample_window(self, sig):
        if sig.shape[1] <= self.window_length:
            return F.pad(sig, (0, self.window_length - sig.shape[1]))
        # choose the timestamp from which we will take window of length 'self.window_length'
        ind = torch.randint(0, sig.shape[1] - self.window_length, size=(1,))
        # return the window starting at ind
        return sig[:, ind : ind + self.window_length]

    def get_libri_item(self, item):
        full_sig, _ = torchaudio.load(self.paths[item])
        full_sig = full_sig.reshape(1, -1)
        sig = self.sample_window(full_sig)
        return sig

    def __getitem__(self, item) -> torch.tensor:
        # getting sample of length 20480 from the audio
        sig = self.get_libri_item(item)
        if self.aug is None:
            return sig, sig, sig

        past, future_pos, future_neg = augment_sequence(sig, self.aug)
        return past, future_pos, future_neg
    

class VoxcelebDataset(Dataset):
    def __init__(
        self,
        root: Union[str, Path], #train-960h with speaker subfolders
        aug: dict[tuple[str], callable],
        window_length: int = 20480,
        mode: str = 'train' # train or val
    ):
        """
        voxceleb2/
            speaker_id_folder/
                utterance_id/
                    wav0.wav
                    wav1.wav
        """
        self.aug = aug
        self.window_length = window_length

        self.speaker2ids = {}
        self.paths = [] #glob.glob(f"{root}/*/*") # speaker_folders/utterance_folders
        speaker_folders = os.listdir(root)
        # first 1000 speaker will be in val data, the rest ~5000 - in train data
        if mode == 'train':
            speaker_folders = speaker_folders[1000:]
        elif mode == 'val': 
            speaker_folders = speaker_folders[:1000]
        else:
            raise ValueError(f"unknown dataset mode {mode}")
        i = 0
        for speaker in speaker_folders:
            utterance_folders = os.listdir(os.path.join(root, speaker))
            self.speaker2ids[speaker] = np.arange(i, i+len(utterance_folders))
            self.paths.extend([os.path.join(root, speaker, x) for x in utterance_folders])
            i += len(utterance_folders)

    def __len__(self):
        return len(self.paths)

    def sample_window(self, sig):
        if sig.shape[1] <= self.window_length:
            return F.pad(sig, (0, self.window_length - sig.shape[1]))
        # choose the timestamp from which we will take window of length 'self.window_length'
        ind = torch.randint(0, sig.shape[1] - self.window_length, size=(1,))
        # return the window starting at ind
        return sig[:, ind : ind + self.window_length]

    def get_item(self, item):
        # sample wav from utterance wavs
        utterance_folder = self.paths[item]
        wavs = os.listdir(utterance_folder)
        wav_id = np.random.choice(len(wavs), 1)
        wav_path = os.path.join(utterance_folder, wavs[int(wav_id)])

        # now read and preprocess wav
        full_sig, _ = torchaudio.load(wav_path)
        full_sig = full_sig.reshape(1, -1)
        sig = self.sample_window(full_sig)
        return sig

    def __getitem__(self, item) -> torch.tensor:
        # getting sample of length 20480 from the audio
        sig = self.get_item(item)
        if self.aug is None:
            return sig, sig, sig

        past, future_pos, future_neg = augment_sequence(sig, self.aug)
        return past, future_pos, future_neg


if __name__ == "__main__":
    data = LibriSpeechOverlap(
        "/workspaces/diploma_repo/data/dev-clean", "dev-clean", "LibriSpeech"
    )
