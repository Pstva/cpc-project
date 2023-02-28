import pytest
import torch
from src.cpc.data import LibriSpeech, BatchSampler
import numpy as np
from src.cpc.loss import sample_positive_negative_ind


class TestBatchSampling:
    BATCH_SIZE = 8

    def test_same_sequence(self):
        dataset = LibriSpeech("data/data_sampled/dev-clean")
        sampler = BatchSampler(
            dataset=dataset, batch_size=self.BATCH_SIZE, mode="same-sequence"
        )

        for i, x in enumerate(sampler):
            cur_speaker_id, cur_seq_id = dataset.speaker_ids[i], dataset.seq_ids[i]
            neg_speaker_ids, negative_seq_ids = np.array(
                [dataset.speaker_ids[j] for j in x[1:]]
            ), np.array([dataset.seq_ids[j] for j in x[1:]])
            # length of the tuple with ids is equal to batch size
            assert len(x) == self.BATCH_SIZE
            # the first sampled should be the number of the batch
            assert x[0] == i
            # all other indexes:
            # 1) are of the same speaker (have the same speaker_id)
            assert all(neg_speaker_ids == cur_speaker_id)
            # 2) are from the same sequence (have the same seq_id)
            assert all(negative_seq_ids == cur_seq_id)

    def test_same_speaker_include_cur(self):
        dataset = LibriSpeech("data/data_sampled/dev-clean")
        sampler = BatchSampler(
            dataset=dataset, batch_size=self.BATCH_SIZE, mode="same-speaker"
        )

        for i, x in enumerate(sampler):
            cur_speaker_id, cur_seq_id = dataset.speaker_ids[i], dataset.seq_ids[i]
            neg_speaker_ids, negative_seq_ids = np.array(
                [dataset.speaker_ids[j] for j in x[1:]]
            ), np.array([dataset.seq_ids[j] for j in x[1:]])
            # length of the tuple with ids is equal to batch size
            assert len(x) == self.BATCH_SIZE
            # the first sampled should be the number of the batch
            assert x[0] == i
            # all other indexes:
            # 1) are of the same speaker (have the same speaker_id)
            assert all(neg_speaker_ids == cur_speaker_id)

    def test_same_speaker_exclude_cur(self):
        dataset = LibriSpeech("data/data_sampled/dev-clean")
        sampler = BatchSampler(
            dataset=dataset,
            batch_size=self.BATCH_SIZE,
            mode="same-speaker",
            include_current_seq=False,
        )

        for i, x in enumerate(sampler):
            cur_speaker_id, cur_seq_id = dataset.speaker_ids[i], dataset.seq_ids[i]
            neg_speaker_ids, negative_seq_ids = np.array(
                [dataset.speaker_ids[j] for j in x[1:]]
            ), np.array([dataset.seq_ids[j] for j in x[1:]])
            # length of the tuple with ids is equal to batch size
            assert len(x) == self.BATCH_SIZE
            # the first sampled should be the number of the batch
            assert x[0] == i
            # all examples are of the same speaker (have the same speaker_id)
            assert all(neg_speaker_ids == cur_speaker_id)
            # are from the different sequences
            assert cur_seq_id not in negative_seq_ids
            assert len(set(negative_seq_ids)) == self.BATCH_SIZE - 1

    def test_mixed_speaker_include_cur(self):
        dataset = LibriSpeech("data/data_sampled/dev-clean")
        sampler = BatchSampler(
            dataset=dataset,
            batch_size=self.BATCH_SIZE,
            mode="same-speaker",
            include_current_seq=False,
        )

        for i, x in enumerate(sampler):
            # length of the tuple with ids is equal to batch size
            assert len(x) == self.BATCH_SIZE
            # the first sampled should be the number of the batch
            assert x[0] == i
            #  speaker_ids in a batch can be all different or not, the same for seq_id

    def test_mixed_speaker_exclude_cur(self):
        dataset = LibriSpeech("data/data_sampled/dev-clean")
        sampler = BatchSampler(
            dataset=dataset,
            batch_size=self.BATCH_SIZE,
            mode="mixed-speaker",
            include_current_seq=False,
        )

        for i, x in enumerate(sampler):
            cur_speaker_id, cur_seq_id = dataset.speaker_ids[i], dataset.seq_ids[i]
            neg_speaker_ids, negative_seq_ids = np.array(
                [dataset.speaker_ids[j] for j in x[1:]]
            ), np.array([dataset.seq_ids[j] for j in x[1:]])
            # length of the tuple with ids is equal to batch size
            assert len(x) == self.BATCH_SIZE
            # the first sample should be the number of the batch
            assert x[0] == i
            # are from the different sequences
            assert cur_seq_id not in negative_seq_ids
            assert len(set(negative_seq_ids)) == self.BATCH_SIZE - 1


def test_sample_positive_negative_ind():
    B, N, emb_dim = 8, 128, 512
    k = 12
    for method in ["same-sequence", "include-current", "exclude-current"]:
        for _ in range(10):
            for n_pos in range(1, 50, 5):
                for n_neg in range(1, 128, 10):
                    pos_win_idx, neg_b_idx, neg_win_idx = sample_positive_negative_ind(
                        B, N - k, n_pos, n_neg, neg_samples_mode=method
                    )

                    # shape eval
                    assert pos_win_idx.shape == (B, n_pos)
                    assert neg_b_idx.shape == (n_neg, B, n_pos)
                    assert neg_win_idx.shape == (n_neg, B, n_pos)

                    # values eval
                    # in pos_win_idx, values can be from 0 to N-k
                    assert pos_win_idx.min() >= 0 and pos_win_idx.max() < N - k
                    # in neg_b_idx, values can be from 0 to B
                    assert neg_b_idx.min() >= 0 and neg_b_idx.max() < B
                    # in neg_win_idx, values can be from 0 to N-k
                    assert neg_win_idx.min() >= 0 and neg_win_idx.max() < N - k

                    # ids eval
                    if method == "same-sequence":
                        # batches id in neg_b_idx should be equal to original batches of positive samples
                        original_batches = (
                            torch.arange(0, B)
                            .view(-1, 1)
                            .expand(1, B, n_pos)
                            .to(neg_b_idx.device)
                        )
                        assert (original_batches != neg_b_idx).sum() == 0
                        # window id in neg_win_idx should not be equal to original window ids of positive samples
                        assert (pos_win_idx.unsqueeze(0) == neg_win_idx).sum() == 0
                    elif method == "include-current":
                        pass
                    else:
                        # batches id in neg_b_idx should not be equal to original batches of positive samples
                        original_batches = (
                            torch.arange(0, B)
                            .view(-1, 1)
                            .expand(1, B, n_pos)
                            .to(neg_b_idx.device)
                        )
                        assert (original_batches == neg_b_idx).sum() == 0
