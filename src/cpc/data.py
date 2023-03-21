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


class LibriSpeech(Dataset):
    def __init__(self, data_path: Union[str, Path]) -> None:
        """
        :param data_path: path to the folder with wav files
        Files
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

    def __len__(self) -> int:
        return len(self.window_paths)

    def __getitem__(self, item) -> torch.tensor:
        _, sig = io.wavfile.read(os.path.join(self.root, self.window_paths[item]))
        sig = torch.from_numpy(sig).view(1, -1)
        return sig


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
    def __init__(self, 
                 root: Union[str, Path], 
                 url: str = 'train-clean-100', 
                 folder_in_archive: str = 'LibriSpeech', 
                 window_length: int = 20480):
        """
        :param root: Path to the directory where the dataset is found or downloaded.
        :param url: The URL to download the dataset from, or the type of the dataset to dowload. Allowed type values are "dev-clean", "dev-other", "test-clean", "test-other", "train-clean-100", "train-clean-360" and "train-other-500". (default: "train-clean-100")
        :param folder_in_archive: The top-level directory of the dataset.
        :param window_length: length of the window that will be sampled from the ith audio in __getitem__(i). Default: 20480
        """
        super().__init__(root=root, url=url, folder_in_archive=folder_in_archive, download=False)
        self.window_length = window_length
        # data for sampling
        self.speaker_ids = np.array([self.get_metadata(i)[3] for i in range(len(self))])
        speakers = set(list(map(int, self.speaker_ids)))
        self.speaker2ids = {}
        for speaker in speakers:
            self.speaker2ids[speaker] = np.nonzero(self.speaker_ids == speaker)

    def sample_window(self, sig):
        if sig.shape[1] <= self.window_length:
            return torch.pad(sig, (0, self.window_length-sig.shape[1]))
        # choose the timestamp from which we will take window of length 'self.window_length'
        ind = torch.randint(0, sig.shape[1] - self.window_length, size=(1, ))
        # return the window starting at ind
        return sig[:, ind:ind+self.window_length]

    def __getitem__(self, item) -> torch.tensor:
        info = super().__getitem__(item)
        full_sig = info[0].reshape(1, -1)
        sig = self.sample_window(full_sig)
        return sig



if __name__ == "__main__":
    data = LibriSpeechOverlap("/workspaces/diploma_repo/data/dev-clean", "dev-clean", "LibriSpeech")