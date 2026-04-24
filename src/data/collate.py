import torch


def tts_collate(batch):
    """Pad variable-length token and mel sequences in a batch."""
    token_lens  = torch.LongTensor([b['token_len'] for b in batch])
    mel_lens    = torch.LongTensor([b['mel_len']   for b in batch])
    speaker_ids = torch.LongTensor([b['speaker_id'] for b in batch])
    n_mels      = batch[0]['mel'].shape[0]

    tokens = torch.zeros(len(batch), token_lens.max(), dtype=torch.long)
    mels   = torch.zeros(len(batch), n_mels, mel_lens.max())

    for i, b in enumerate(batch):
        tokens[i, :b['token_len']] = b['tokens']
        mels[i, :, :b['mel_len']]  = b['mel']

    return {
        'tokens':      tokens,
        'token_lens':  token_lens,
        'mels':        mels,
        'mel_lens':    mel_lens,
        'speaker_ids': speaker_ids,
        'texts':       [b['text'] for b in batch],
    }
