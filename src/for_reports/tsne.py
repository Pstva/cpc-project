import torch
import numpy as np
import tqdm
from torch import nn
from ..cpc.data import LibriSpeech
from sklearn.manifold import TSNE
import matplotlib.pyplot as plt


def obtain_cpc_features(cpc_model: nn.Module, dataset: LibriSpeech, num_speakers: int = 10, avg_over_seq: bool = True, use_emb='c_mean', device='cuda'):

    device = torch.device(device)

    unique_speakers = np.unique(dataset.metadata[:, 1])[:num_speakers]
    ids = np.where(np.isin(dataset.metadata[:, 1], unique_speakers))[0]

    dataset.window_paths = [dataset.window_paths[i] for i in range(len(dataset.window_paths)) if i in ids]
    dataset.metadata = dataset.metadata[ids, :]

    full_features = []
    speaker_ids = []

    cpc_model.to(device)

    def get_emb(cpc_model, use_emb):
        z_emb, c_emb = cpc_model.model(sig.to(device))
        if use_emb == 'z_mean':
            full_features.append(z_emb[:, :, :].mean(dim=1).detach().cpu().numpy())
            emb_size = 512
        if use_emb == 'z':
            full_features.append(z_emb[:, :, :].detach().cpu().numpy())
            emb_size = 512
        if use_emb == 'c_mean':
            full_features.append(c_emb[:, :, :].mean(dim=1).detach().cpu().numpy())
            emb_size = 256
        if use_emb == 'c_last':
            full_features.append(c_emb[:, -1, :].detach().cpu().numpy())
            emb_size = 256
        if use_emb == 'c':
            full_features.append(c_emb[:, :, :].detach().cpu().numpy())
            emb_size = 256
        return emb_size

    if not avg_over_seq:
        for i in tqdm.tqdm(range(len(dataset))):
            sig = dataset[i].unsqueeze(0)
            speaker_ids.append(dataset.metadata[i, 1])
            emb_size = get_emb(cpc_model, use_emb)
    else:
        unique_seq_ids = np.unique(dataset.metadata[:, -2])
        for seq_id in tqdm.tqdm(unique_seq_ids):
            features = []
            ids = np.where(dataset.metadata[:, -2] == seq_id)[0]
            for id in ids:
                sig = dataset[id].unsqueeze(0)
                emb_size = get_emb(cpc_model, use_emb)
            full_features.append(np.mean(np.array(features), axis=0))
            speaker_ids.append(dataset.metadata[id, 1])

    return np.stack(full_features).reshape(-1, emb_size), speaker_ids


def make_tsne_visualization(model, data, num_speakers=10, avg_over_seq=False, use_emb='c_mean', device='cuda'):
    features, speaker_ids = obtain_cpc_features(model, data, num_speakers=num_speakers, avg_over_seq=avg_over_seq,
                                                use_emb=use_emb, device=device)
    features_embedded = TSNE(n_components=2, learning_rate='auto', early_exaggeration=20, init='pca').fit_transform(
        features)
    plt.figure(figsize=(10, 10))
    plt.scatter(features_embedded[:, 0], features_embedded[:, 1], s=1, c=speaker_ids)


def tsne_features(model, data, num_speakers=10, avg_over_seq=False, use_emb='c_mean', device='cuda'):
    features, speaker_ids = obtain_cpc_features(model, data, num_speakers=num_speakers, avg_over_seq=avg_over_seq,
                                                use_emb=use_emb, device=device)
    features_embedded = TSNE(n_components=2, learning_rate='auto', early_exaggeration=20, init='pca').fit_transform(
        features)
    return features_embedded[:, 0], features_embedded[:, 1], speaker_ids
