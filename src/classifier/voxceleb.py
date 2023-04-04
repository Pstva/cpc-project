from torchaudio.datasets import VoxCeleb1Identification
from torchaudio.transforms import Resample
from typing import Union
from pathlib import Path
import torch
import torch.nn.functional as F


class VoxCelebDataset(VoxCeleb1Identification):
    def __init__(
        self,
        data_path: Union[str, Path],
        subset: str = "train",
        meta_url: str = "https://www.robots.ox.ac.uk/~vgg/data/voxceleb/meta/iden_split.txt",
        download: bool = False,
        audio_len: int = 132000,
        sample_rate: int = 16000,
        speaker_num: int = 1251,
    ) -> None:
        """
        (VoxCeleb1Identification params:)
        :param data_path: path to the folder with the data
        :param subset: subset to use, ("train", "dev", "test")
        :param meta_url: url with audio split to subsets
        :param download: whether to download the dataset

        :param audio_len: length of the audios
        :param sample_rate: sample rate of the audios to return
        :param speaker_num: number of speakers to take (maximum 1251)

        """
        super().__init__(
            root=data_path, subset=subset, meta_url=meta_url, download=download
        )
        self.audio_len = audio_len
        self.sample_rate = sample_rate
        self.ids = []

        # if number of speakers to use less than number of speakers in the dataset, than susbset audios with first speaker_num speakers
        if speaker_num < 1251:
            for i in range(super().__len__()):
                _, _, speaker, _ = super().get_metadata(i)
                if speaker < speaker_num:
                    self.ids.append(i)
        else:
            self.ids = [i for i in range(super().__len__())]

    def _get_avg_len(self) -> float:
        """
        returns the average len of the audios in the dataset
        """
        total = 0
        count = 0
        for i in range(len(self)):
            sig, sr, speaker, _ = super().__getitem__(i)
            # resampling if needed
            if sr != self.sample_rate:
                t = Resample(sr, self.sample_rate)
                sig = t(sig)

            total += sig.shape[-1]
            count += 1
        return total / count

    def __len__(self) -> int:
        return len(self.ids)

    def __getitem__(self, item: int) -> tuple[torch.tensor, int]:
        sig, sr, speaker, _ = super().__getitem__(self.ids[item])
        # resampling if needed
        if sr != self.sample_rate:
            t = Resample(sr, self.sample_rate)
            sig = t(sig)

        # converting number of channels to 1, if needed
        if sig.shape[0] > 1:
            sig = torch.mean(sig, dim=0).unsqueeze(0)

        # cropping or padding
        sig = sig.reshape(1, sig.shape[-1])[:, : self.audio_len]
        if sig.shape[-1] < self.audio_len:
            sig = F.pad(sig, (0, self.audio_len - sig.shape[-1]))

        return sig, torch.tensor(speaker - 1, dtype=torch.long)


if __name__ == "__main__":
    dataset = VoxCelebDataset(
        "/workspaces/diploma_repo/data/voxceleb1ident/", "train", download=False
    )
    print(dataset._get_avg_len())
