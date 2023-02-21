import torch
import os
from torch.utils.data.sampler import Sampler
from torch.utils.data import Dataset, DataLoader
import numpy as np
from scipy import io
from pathlib import Path
from typing import Union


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
        return len(self.dataset)

    def __iter__(self):
        if self.deterministic:
            np.random.seed(10)

        # each window appear as a positive sample
        for item in self.dataset.metadata:
            id, speaker_id, seq_id, win_id = item
            # choose items-candidates for negative samples
            # depending on mode and include_current_seq
            if self.mode == "mixed-speaker":
                mask = self.dataset.metadata[:, 1] != speaker_id
            elif self.mode == "same-speaker" or self.mode == "same-sequence":
                mask = self.dataset.metadata[:, 1] == speaker_id
            else:
                raise ValueError(f"unknown mode {self.mode} for BatchSampler")

            ids_for_negative = self.dataset.metadata[mask][:, 0]
            # sample batch_size-1 negative samples from ids_for_negative
            selected_ids_inds = np.random.choice(
                len(ids_for_negative) - 1, replace=False, size=self.batch_size - 1
            )
            neg_samples_id = ids_for_negative[selected_ids_inds]

            yield tuple([id] + neg_samples_id.tolist())
