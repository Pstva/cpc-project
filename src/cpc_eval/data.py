"""
All datasets return original audios from datasets cutted/padded to the max length
"""

import torch
from torch import nn
import numpy as np
import pandas as pd
from torch.nn import functional as F
from torch.utils.data import Dataset
import torchaudio
from torchaudio.datasets import LIBRISPEECH, VoxCeleb1Identification, VoxCeleb1Verification
from torchaudio.transforms import Resample

from typing import Union
from pathlib import Path

import glob

import os
from scipy import io

def make_one_size(sig: torch.tensor, max_size: int) -> tuple[torch.tensor, torch.tensor]:
    """
    :param sig: signal of shape [C, N], 
        where C - the number of channels
              N - the length of the signal
    :param max_size: necessary length of the signal (of its second dimension)

    returns 
        + signal of shape [C, max_size] (cutted or cropped to max_size)
        + mask of shape [1, max_size] (for identifing original audio signal)
    """
    # cropping or padding
    orig_length = min(max_size, sig.shape[-1])
    sig = sig[:, : max_size]
    if sig.shape[-1] < max_size:
        sig = F.pad(sig, (0, max_size - sig.shape[-1]))

    mask = torch.zeros(size=(max_size,), dtype=torch.bool)
    mask[:orig_length] = 1
    return sig, mask


def resample(sig: torch.tensor, real_sr: int, need_sr: int) -> torch.tensor:
    """
    :param sig: signal of shape [C, N], 
        where C - the number of channels
              N - the length of the signal
    :param real_sr: original sample rate of the signal
    :param need_sr: sample rate to convert to
    resample signal to need_sr from real_sr (if needed)
    returns resampled signal
    """
    if need_sr != real_sr:
        sig = Resample(real_sr, need_sr)(sig)
    return sig


def make_one_channel(sig: torch.tensor) -> torch.tensor:
    """
    :param sig: signal of shape [C, N], 
        where C - the number of channels
              N - the length of the signal
    convert signal to one-channel signal (if needed)
    """
    if sig.shape[0] > 1:
        sig = torch.mean(sig, dim=0).unsqueeze(0)
    return sig


##### Phoneme Classification task #####
# only on LibriSpeech train-clean-100, only when one phoneme is represented by window of length 10 ms
# non-overlapped windows of length 20480 will be used

class PhoneLibriDataset(Dataset):
    def __init__(
        self,
        data_path: Union[str, Path],
        split_path: Union[str, Path],
        converted_aligned_phones_path: Union[str, Path],
    ):
        """
        :param data_path: path to the folder with wav files (each wav is 1.28 sec length)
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
        self.converted_aligned_phones = self.read_converted_aligned_phones(
            converted_aligned_phones_path
        )

    def __len__(self) -> int:
        return len(self.window_paths)

    @staticmethod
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

    def __getitem__(self, item: int) -> tuple[torch.tensor, torch.tensor, torch.tensor]:
        """
        returns audio of length 20480, mask (downsampled) and phone labels
        """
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
        return sig, mask, y



##### Sequence Classification task ####

class SpeakerLibriDataset(LIBRISPEECH):
    """
    Class for speaker classification tasks on LibriSpeech dataset
    """
    def __init__(
        self,
        root: Union[str, Path],
        split_path: Union[str, Path] = None,
        url: str = "train-clean-100",
        folder_in_archive: str = "LibriSpeech",
        max_size: int = 10,
        sample_rate: int = 16000,
        speaker2id: dict[int, int] = None,
    ):
        """
        :param root: Path to the directory where the dataset is found or downloaded.
        :param subset: susbset of the data, one of ['train', 'val', 'test']
        :param split_path: path to the txt file with audio ids that will be used
        :param url: The URL to download the dataset from, or the type of the dataset to dowload. 
            Allowed type values are "dev-clean", "dev-other", "test-clean", "test-other", "train-clean-100", 
            "train-clean-360" and "train-other-500". (default: "train-clean-100")
        :param folder_in_archive: The top-level directory of the dataset.
        :param max_size: maximum length of the audio to return (in seconds). If the length is less/bigger than max_size, 
            the audio is padded/cutted to the necessary size
        :param sample_rate: necessary sample rate of the audio. Resample audio, if its sample rate is different
        :param speaker2id: dictionary, where key is the original speaker_id, value - new speaker_id for training
            if None, then create new one while training (in speaker classidication only)
        """
        super().__init__(
            root=root, url=url, folder_in_archive=folder_in_archive, download=False
        )

        # if None, then create new one
        if speaker2id is None:
            self.speaker2id = {}
        else:
            self.speaker2id = speaker2id

        with open(split_path, "r") as f:
            split_files = {line.strip() for line in f}

        self.ids = []
        for i in range(super().__len__()):
            _, _, _, speaker, chapter, utterance = super().get_metadata(i)
            file_id = "-".join([str(speaker), str(chapter), f"{utterance:04d}"]) 
            if file_id in split_files:
                self.ids.append(i)
            # speaker2id - dictionary with real speaker id - enumerated speaker id correspondence
            if speaker not in self.speaker2id:
                self.speaker2id[speaker] = len(self.speaker2id)

        self.max_size = max_size * sample_rate
        self.sample_rate = sample_rate

    def __len__(self) -> int:
        return len(self.ids)

    def __getitem__(self, n: int) -> tuple[torch.tensor, torch.tensor, torch.tensor]:
        """
        returns [sig, mask, speaker_id] for speaker classification task
        """
        id = self.ids[n]
        sig, sr, _, speaker, _, _ = super().__getitem__(id)

        sig = resample(sig, sr, self.sample_rate)
        sig = make_one_channel(sig)
        sig, mask = make_one_size(sig, self.max_size)

        return sig, mask, torch.tensor(self.speaker2id[speaker], dtype=torch.long)
            

class VoxcelebDataset(VoxCeleb1Identification):
    """
    Class for speaker identification task on Voxceleb1 dataset
    """
    def __init__(self, 
                root: Union[str, Path],
                subset: str,
                sample_rate: int = 16000,
                max_size: int = 10,
                meta_url: str = 'https://www.robots.ox.ac.uk/~vgg/data/voxceleb/meta/iden_split.txt') -> None:
        """
        :param root: path to rhe root folder of the dataset
        :param subset: subset of the data, one of ["train", "dev", "test"]
        :param max_size: maximum length of the audio to return (in seconds). If the length is less/bigger than max_size, 
            the audio is padded/cutted to the necessary size
        :param sample_rate: necessary sample rate of the audio. Resample audio, if its sample rate is different
        :param meta_url: the url of meta file that contains the list of subset labels and file paths.
        """
        super().__init__(root=root, subset=subset, meta_url=meta_url, download=False)
        self.sample_rate = sample_rate
        self.max_size = max_size * sample_rate

        self.speaker2id = {}
        for i in range(len(self)):
            _, _, speaker, _ = super().__getitem__(i)
            if speaker not in self.speaker2id:
                self.speaker2id[speaker] = len(self.speaker2id)

    def __getitem__(self, item: int) -> tuple[torch.tensor, int]:
        sig, sr, speaker, _ = super().__getitem__(item)
        
        sig = resample(sig, sr, self.sample_rate)
        sig = make_one_channel(sig)
        sig, mask = make_one_size(sig, self.max_size)

        speaker = self.speaker2id[speaker]

        # return sig, mask, torch.tensor(speaker - 1, dtype=torch.long)
        return sig, mask, torch.tensor(speaker, dtype=torch.long)


class SHALDataset(Dataset):
    def __init__(self, 
                 root: str,
                 subset: str,
                 sample_rate: int = 16000,
                 max_size: int = 10
                 ) -> None:
        """
        :param root: root folder with the dataset, structure:
        root/:
                speaker_id0/:
                    wavs
                speaker_id1/:
                    wavs
                ...
        format:
            speaker_id0/wav_name.wav
        :param subset: subset of the data, one of ["train", "val", "test"]
        :param max_size: maximum length of the audio to return (in seconds). If the length is less/bigger than max_size, 
            the audio is padded/cutted to the necessary size
        :param sample_rate: necessary sample rate of the audio. Resample audio, if its sample rate is different
        """
        super().__init__()
        all_paths = glob.glob(f"{root}/*/*")
        self.paths = [p for p in all_paths if self.define_split(p) == subset]
        self.speaker_ids = [int(os.path.basename(p).split("_")[0])-1 for p in self.paths]
        self.sample_rate = sample_rate
        self.max_size = max_size * sample_rate

    @staticmethod
    def define_split(audio_path) -> str:
        """
        :param audio_path: path to the audio from the root folder
        returns split which the audio belongs to, one of ["train", "val", "test"]
        """
        phrase_id = os.path.basename(audio_path).split("_")[3]
        if phrase_id.startswith("d"): #d00*, 209 utterances per speaker
            return "train"
        if phrase_id in ["s001", "t001", "t002", "t003"]: # 16 utterances per speaker
            return "val"
        if phrase_id in ["s002", "t004", "t005", "t006"] or phrase_id.startswith("L"): # 18 utterances per speaker
            return "test"

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, item) -> tuple[torch.tensor, torch.tensor, torch.tensor]:
        """
        returns tensor for audio and speaker id for training and evaluation
        """
        audio_path = self.paths[item]
        sig, sr = torchaudio.load(audio_path)

        sig = resample(sig, sr, self.sample_rate)
        sig = make_one_channel(sig)
        sig, mask = make_one_size(sig, self.max_size)

        speaker = self.speaker_ids[item]
        return sig, mask, torch.tensor(speaker, dtype=torch.long)


class SpeechCommandsDataset(Dataset):
    def __init__(self, 
                 root: str, 
                 subset: str,
                 val_split_files: str,
                 test_split_files: str,
                 sample_rate: int = 16000,
                 max_size: int = 1,
                 ) -> None:
        """
        :param root: root folder with the dataset, structure:
        root/:
            class1_name/:
                wavs
            class2_name/:
                wavs
            ....
        :param subset: subset of the data, one of ["train", "val", "test"]
        :param val_split_files: txt file with names of the files for validation split
        :param test_split_files: txt file with names of the files for test split
            files in format: "class_name/wav_name.wav"
        :param max_size: maximum length of the audio to return (in seconds). If the length is less/bigger than max_size, 
            the audio is padded/cutted to the necessary size
            speechcommands audio are all of length 1 sec (should be)
        :param sample_rate: necessary sample rate of the audio. Resample audio, if its sample rate is different
        """
        super().__init__()

        self.root = root
        self.sample_rate = sample_rate
        self.max_size = max_size * sample_rate

        val_paths = []
        test_paths = []
        with open(val_split_files, 'r') as f:
            for line in f:
                val_paths.append(line.strip())

        with open(test_split_files, 'r') as f:
            for line in f:
                test_paths.append(line.strip())

        if subset == 'val':
            self.paths = val_paths
        elif subset == 'test':
            self.paths = test_paths
        elif subset == 'train':
            val_paths, test_paths = set(val_paths), set(test_paths)
            all_paths = [p[len(f"{root}/"):] for p in glob.glob(f"{root}/*/*")]
            self.paths = [p for p in all_paths if p not in val_paths and p not in test_paths and os.path.dirname(p) != "_background_noise_"]
        classes_names = sorted([x for x in os.listdir(root) if os.path.isdir(os.path.join(root, x)) and x != "_background_noise_"])
        self.class2id = {k: i for i, k in enumerate(classes_names)}

    def __len__(self) -> int:
        return len(self.paths)

    def define_speaker(self, audio_path):
        class_name = os.path.dirname(audio_path)
        return self.class2id[class_name]

    def __getitem__(self, item) -> tuple[torch.tensor, torch.tensor, torch.tensor]:
        audio_path = self.paths[item]
        sig, sr = torchaudio.load(os.path.join(self.root, audio_path))
        sig = resample(sig, sr, self.sample_rate)
        sig = make_one_channel(sig)
        sig, _ = make_one_size(sig, self.max_size)
        mask = torch.ones(size=(self.max_size,), dtype=torch.bool)

        speaker_id = self.define_speaker(audio_path)
 
        return sig, mask, torch.tensor(speaker_id, dtype=torch.long)


class SamromurDataset(Dataset):
    def __init__(self, 
                 root: str, 
                 subset: str,
                 metadata_path: str,
                 class_task: str,
                 sample_rate: int = 16000,
                 max_size: int = 10,
                 ) -> None:
        """
        :param root: root folder with the dataset, structure:
            root/:
                train/:
                    speaker0/:
                        flacs
                    ...
                test/:
                    speaker110/:
                        flacs
                    ...

                ddev/:
                    speaker110/:
                        flacs
                    ...

        :param subset: subset of the data, one of ["train", "val", "test"]
        :param metadata_path: path to metadata.tsv file
        :param class_task: classification task - one of ['age', 'gender']
        :param max_size: maximum length of the audio to return (in seconds). If the length is less/bigger than max_size, 
            the audio is padded/cutted to the necessary size
        :param sample_rate: necessary sample rate of the audio. Resample audio, if its sample rate is different
        """
        super().__init__()

        self.root = root
        self.sample_rate = sample_rate
        self.max_size = max_size * sample_rate
        assert class_task in ['age', 'gender']
        self.class_task = class_task
        self.speaker2label = self.define_label(metadata_path)
        
        if subset == 'train':
            self.paths = glob.glob(f"{root}/train/*/*")
        elif subset == 'val':
            self.paths = glob.glob(f"{root}/dev/*/*")
        elif subset == 'test':
            self.paths = glob.glob(f"{root}/test/*/*")
        self.paths = [p for p in self.paths if int(os.path.basename(p).split('-')[0]) in self.speaker2label]

    def define_label(self, metadata_path: str) -> dict[int, int]:
        """
        Creates dictionary {speaker_id: label} that maps speaker to its age|gender binary label
        """
        data = pd.read_csv(metadata_path, sep='\t')
        if self.class_task == 'age':
            data['label'] = data['age'].apply(lambda x: 1 if x == '13-17'or int(x) >= 12 else 0)
        else:
            data['label'] = data['gender'].apply(lambda x: 0 if x == 'male' else 1)
        data = data[['speaker_id', 'label']].drop_duplicates()
        speaker2labels = {int(speaker): label for speaker, label in zip(data['speaker_id'].tolist(), data['label'].tolist())}
        return speaker2labels

    def __len__(self) -> int:
        return len(self.paths)
    
    def __getitem__(self, item) -> tuple[torch.tensor, torch.tensor, torch.tensor]:
        audio_path = self.paths[item]
        sig, sr = torchaudio.load(audio_path)
        sig = resample(sig, sr, self.sample_rate)
        sig = make_one_channel(sig)
        sig, mask = make_one_size(sig, self.max_size)

        speaker_id = int(os.path.basename(audio_path).split('-')[0])
        label = self.speaker2label[speaker_id]
 
        return sig, mask, torch.tensor(label, dtype=torch.long)



if __name__ == "__main__":
    # # train LibriSpeech speaker
    # dataset = LibriDataset(
    #     root="/workspaces/diploma_repo/data/train-clean-100",
    #     split_path="/workspaces/diploma_repo/data/for_classification/train_clean_split/train_split.txt",
    #     task="speaker"
    # )
    # print(len(dataset))
    # sig, mask, y = dataset[100]
    # print(sig.shape, mask.shape, y.shape, y)

    # # train LibriSpeech phone
    # dataset = LibriDataset(
    #     root="/workspaces/diploma_repo/data/train-clean-100",
    #     split_path="/workspaces/diploma_repo/data/for_classification/train_clean_split/train_split.txt",
    #     task="phone",
    #     aligned_phones_txt='/workspaces/diploma_repo/data/converted_aligned_phones/converted_aligned_phones.txt'
    # )

    # # train LibriSpeech phone test split
    # dataset = LibriDataset(
    #     root="/workspaces/diploma_repo/data/train-clean-100",
    #     split_path="/workspaces/diploma_repo/data/for_classification/train_clean_split/test_split.txt",
    #     task="phone",
    #     aligned_phones_txt='/workspaces/diploma_repo/data/converted_aligned_phones/converted_aligned_phones.txt'
    # )
    # print(len(dataset))
    # sig, mask, y = dataset[100]
    # print(sig.shape, mask.shape, y.shape, y)

    # # test LibriSpeech speaker
    # dataset = LibriDataset(
    #     root="/workspaces/diploma_repo/data/test-clean",
    #     split_path="/workspaces/diploma_repo/data/for_classification/test_clean_split/test_split.txt",
    #     task="speaker",
    #     url="test-clean"
    # )

    # print(len(dataset))
    # sig, mask, y = dataset[100]
    # print(sig.shape, mask.shape, y.shape, y)

    # # Chinese dataset
    # dataset = SHALDataset("/workspaces/diploma_repo/data/SHALCAS22A/corpus", "train")
    # print(len(dataset))
    # print(dataset[10])

    # dataset = SHALDataset("/workspaces/diploma_repo/data/SHALCAS22A/corpus", "val")
    # print(len(dataset))
    # print(dataset[10])

    # dataset = SHALDataset("/workspaces/diploma_repo/data/SHALCAS22A/corpus", "test")
    # print(len(dataset))
    # print(dataset[10])


    # dataset = SpeechCommandsDataset("/workspaces/diploma_repo/data/speech_commands_v0.01", 
    #                                 subset="train",
    #                                 val_split_files="/workspaces/diploma_repo/data/speech_commands_v0.01/validation_list.txt",
    #                                 test_split_files="/workspaces/diploma_repo/data/speech_commands_v0.01/testing_list.txt")

    # print(len(dataset))
    # print(dataset[100])
    # print(len(dataset.class2id), dataset.class2id)

    # dataset = SpeechCommandsDataset("/workspaces/diploma_repo/data/speech_commands_v0.01", 
    #                                 subset="val",
    #                                 val_split_files="/workspaces/diploma_repo/data/speech_commands_v0.01/validation_list.txt",
    #                                 test_split_files="/workspaces/diploma_repo/data/speech_commands_v0.01/testing_list.txt")

    # print(len(dataset))
    # print(dataset[100])
    # print(len(dataset.class2id), dataset.class2id)

    # dataset = SpeechCommandsDataset("/workspaces/diploma_repo/data/speech_commands_v0.01", 
    #                                 subset="test",
    #                                 val_split_files="/workspaces/diploma_repo/data/speech_commands_v0.01/validation_list.txt",
    #                                 test_split_files="/workspaces/diploma_repo/data/speech_commands_v0.01/testing_list.txt")

    # print(len(dataset))
    # print(dataset[100])
    # print(len(dataset.class2id), dataset.class2id)

    dataset = SpeechCommandsDataset("/workspaces/diploma_repo/data/speech_commands_v0.02", 
                                    subset="train",
                                    val_split_files="/workspaces/diploma_repo/data/speech_commands_v0.02/validation_list.txt",
                                    test_split_files="/workspaces/diploma_repo/data/speech_commands_v0.02/testing_list.txt")

    print(len(dataset))
    print(dataset[100])
    print(len(dataset.class2id), dataset.class2id)

    dataset = SpeechCommandsDataset("/workspaces/diploma_repo/data/speech_commands_v0.02", 
                                    subset="val",
                                    val_split_files="/workspaces/diploma_repo/data/speech_commands_v0.02/validation_list.txt",
                                    test_split_files="/workspaces/diploma_repo/data/speech_commands_v0.02/testing_list.txt")

    print(len(dataset))
    print(dataset[100])
    print(len(dataset.class2id), dataset.class2id)

    dataset = SpeechCommandsDataset("/workspaces/diploma_repo/data/speech_commands_v0.02", 
                                    subset="test",
                                    val_split_files="/workspaces/diploma_repo/data/speech_commands_v0.02/validation_list.txt",
                                    test_split_files="/workspaces/diploma_repo/data/speech_commands_v0.02/testing_list.txt")

    print(len(dataset))
    print(dataset[100])
    print(len(dataset.class2id), dataset.class2id)



    # dataset = AgeGenderSamromurDataset("/workspaces/diploma_repo/data/samromur_children_21.09", 
    #                                    'train', 
    #                                    "/workspaces/diploma_repo/data/samromur_children_21.09/metadata.tsv")
    # print(len(dataset))
    # print(dataset[100])

    # dataset = AgeGenderSamromurDataset("/workspaces/diploma_repo/data/samromur_children_21.09", 
    #                                    'val', 
    #                                    "/workspaces/diploma_repo/data/samromur_children_21.09/metadata.tsv")
    # print(len(dataset))
    # print(dataset[100])

    # dataset = AgeGenderSamromurDataset("/workspaces/diploma_repo/data/samromur_children_21.09", 
    #                                    'test', 
    #                                    "/workspaces/diploma_repo/data/samromur_children_21.09/metadata.tsv")
    # print(len(dataset))
    # print(dataset[100])
