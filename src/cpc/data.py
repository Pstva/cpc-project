import torch
import os
from torch.utils.data.sampler import Sampler
from torch.utils.data import Dataset, DataLoader
import numpy as np
from scipy import io
from pathlib import Path
from typing import Union
from copy import deepcopy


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


# class BatchSampler(Sampler):
#     def __init__(
#         self,
#         dataset: LibriSpeech,
#         batch_size: int,
#         mode: str = "mixed-speaker",
#         drop_last: bool = True,
#         deterministic: bool = False,
#     ) -> None:
#         """
#         :param dataset: LibriSpeech dataset
#         :param batch_size: batch size
#         :param mode: method for negative sampling - one of ['same-speaker', 'mixed-speaker', 'same-sequence']
#         :param deterministic: if True, indices for positive and negative samples are derived deterministically for each epoch
#         """
#         super().__init__(data_source=dataset)
#         self.dataset = dataset
#         self.batch_size = batch_size
#         self.mode = mode
#         self.drop_last = drop_last
#         self.deterministic = deterministic

#     def __len__(self) -> int:
#         return len(self.dataset)

#     def __iter__(self):
#         if self.deterministic:
#             np.random.seed(10)

#         # each window appear as a positive sample
#         for item in self.dataset.metadata:
#             id, speaker_id, seq_id, win_id = item
#             # choose items-candidates for negative samples
#             # depending on mode and include_current_seq
#             if self.mode == "mixed-speaker":
#                 mask = self.dataset.metadata[:, 1] != speaker_id
#             elif self.mode == "same-speaker" or self.mode == "same-sequence":
#                 mask = self.dataset.metadata[:, 1] == speaker_id
#             else:
#                 raise ValueError(f"unknown mode {self.mode} for BatchSampler")

#             ids_for_negative = self.dataset.metadata[mask][:, 0]
#             # sample batch_size-1 negative samples from ids_for_negative
#             selected_ids_inds = np.random.choice(
#                 len(ids_for_negative) - 1, replace=False, size=self.batch_size - 1
#             )
#             neg_samples_id = ids_for_negative[selected_ids_inds]

#             yield tuple([id] + neg_samples_id.tolist())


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
