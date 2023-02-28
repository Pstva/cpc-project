import torch
import torch.nn.functional as F


def info_nce_loss(
    query: torch.tensor,
    z_pos: torch.tensor,
    z_neg: torch.tensor,
    temperature: float = 0.01,
) -> tuple[torch.tensor, torch.tensor]:
    """
    Calculates Info_NCE_loss and accuracy for the given query, positive and negative examples
    :param z_emb: query embeddings from Encoder of shape [B, emb_size]
    :param z_pred_pos: predicted embeddings from Decoder for positive examples of shape [B, emb_size]
    :param z_pred_neg: predicted embeddings from Decoder for negative examples of shape [B, n_neg, emb_size]
    :return: loss, accuracy of predicting positive examples

    reference: https://github.com/RElbers/info-nce-pytorch/blob/main/info_nce/__init__.py
    """
    # Normalize to unit vectors
    query = F.normalize(query, dim=-1)
    z_pos = F.normalize(z_pos, dim=-1)
    z_neg = F.normalize(z_neg, dim=-1)

    # cosine between query and z_pos
    positive_logit = torch.sum(query * z_pos, dim=1, keepdim=True)

    # cosine between query and z_neg
    query = query.unsqueeze(1)
    negative_logits = query @ z_neg.transpose(-2, -1)
    negative_logits = negative_logits.squeeze(1)

    # First index in last dimension are the positive samples
    logits = torch.cat([positive_logit, negative_logits], dim=1)
    labels = torch.zeros(len(logits), dtype=torch.long, device=query.device)

    # accuracy of predicting positive samples
    # when for some batch b, logits[b, 0] > logits[b, j] (for each j > 0), then the prediction is considered as correct
    # otherwise, it is incorrect
    acc = torch.sum(torch.argmax(logits, dim=1) == 0) / logits.shape[0]

    return F.cross_entropy(logits / temperature, labels), acc


def sample_positive_negative_ind(
    b: int,
    n: int,
    positive_num: int,
    negative_num: int,
    random_seed: int = None,
    device: str = "cuda",
    neg_samples_mode: str = "include-current",
) -> tuple[torch.tensor, torch.tensor, torch.tensor]:
    """
    Function for sampling positive and negative examples for InfoNCELoss calculations
    for a given batch size and number of samples of z_emb
    :param b: batch size (B)
    :param n: number of samples in a batch (n) from which positive and negative examples can be sampled
    :param positive_num: the number of positive examples to sample for each batch, -1 for using each window as a positive example
    :param negative_num: the number of negative examples to sample for each positive sample
    :param random_seed: if not None, then the seed that is used for sampling indices in torch.Generator
    :param device: cuda or cpu
    :param neg_samples_mode: method of sampling negative examples,
        one of ['same-sequence', 'include-current', 'exclude-current']
    :return: (sampled window (row) indices for positive examples of shape [B, positive_num],
             sampled batch (row) indices for negative examples of shape [negative_num, B, positive_num],
             sampled window (column) indices for negative examples of shape [negative_num, B, positive_num])
    """
    if device == "cuda":
        device = torch.device("cuda")
    else:
        device = torch.device("cpu")
    generator = torch.Generator(device=device)
    if random_seed is not None:
        generator.manual_seed(random_seed)
    else:
        generator.seed()

    # sampling positive_num positive examples
    if positive_num > 0:
        # sampling positive_num positive examples for each sequence (batch)
        pos_win_idx = torch.randint(
            0, n, size=(b, positive_num), device=device, generator=generator
        )

    # using full batch as a [b, n] positive examples
    elif positive_num == -1:
        # original window idx of positive samples
        # just 0...n-1 for each batch
        pos_win_idx = torch.arange(0, n).expand(b, n)
        positive_num = n
    else:
        assert ValueError(f"positive_num can be -1 or >0, {positive_num} is given")

    # sampling b * negative_num * positive_num batch ids for negative examples
    if neg_samples_mode == "same-sequence":
        # no sampling, just real original batch ids of correspinding positive examples
        neg_b_idx = (
            torch.arange(b)
            .view(-1, 1)
            .expand(b, positive_num)
            .expand(negative_num, b, positive_num)
        )
    elif neg_samples_mode == "include-current":
        # sample how much we add to original b
        batch_add = torch.randint(
            1,
            b + 1,
            (b * positive_num * negative_num,),
            device=device,
            generator=generator,
        )
        # original batches indices of positive examples
        # original_batches[i, :] = i
        original_batches = (
            torch.arange(b, device=device).view(-1, 1).expand(1, b, positive_num)
        )
        # adding batch_add to original_batches and obtain sampled batch ids for negative examples
        # for a positive sample from ith batch, sampled batch for negative sample can be equal to i
        neg_b_idx = (
            original_batches + batch_add.view(negative_num, b, positive_num)
        ) % b
    else:
        batch_add = torch.randint(
            1, b, (b * positive_num * negative_num,), device=device, generator=generator
        )
        original_batches = (
            torch.arange(b, device=device).view(-1, 1).expand(1, b, positive_num)
        )
        # for a positive sample from ith batch, sampled batch for negative sample will not be equal to i
        neg_b_idx = (
            original_batches + batch_add.view(negative_num, b, positive_num)
        ) % b

    # sampling b * negative_num * negative_num window ids for negative examples
    if neg_samples_mode == "same-sequence":
        # sample how much we add to original window id
        win_add = torch.randint(
            1, n, (b * positive_num * negative_num,), device=device, generator=generator
        )
        neg_win_idx = (
            pos_win_idx.unsqueeze(0) + win_add.reshape(negative_num, b, positive_num)
        ) % n
    else:
        neg_win_idx = torch.randint(
            0, n, (b * positive_num * negative_num,), device=device, generator=generator
        ).view(negative_num, b, positive_num)

    return pos_win_idx, neg_b_idx, neg_win_idx
