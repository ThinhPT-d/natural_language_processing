import torch
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import Dataset

class Multi30kDataset(Dataset):
    def __init__(self, path_en, path_fr, vocab_en, vocab_fr, tokenizer_en, tokenizer_fr):
        self.data = []
        with open(path_en, 'r', encoding='utf-8') as f_en, \
             open(path_fr, 'r', encoding='utf-8') as f_fr:
            for line_en, line_fr in zip(f_en, f_fr):
                self.data.append((line_en.strip(), line_fr.strip()))
        
        self.vocab_en = vocab_en
        self.vocab_fr = vocab_fr
        self.tokenizer_en = tokenizer_en
        self.tokenizer_fr = tokenizer_fr

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        src_text, trg_text = self.data[idx]
        
        # Tokenize và chuyển thành số (Indices)
        src_tokens = [self.vocab_en['<sos>']] + \
                     [self.vocab_en[token] for token in self.tokenizer_en(src_text)] + \
                     [self.vocab_en['<eos>']]
        
        trg_tokens = [self.vocab_fr['<sos>']] + \
                     [self.vocab_fr[token] for token in self.tokenizer_fr(trg_text)] + \
                     [self.vocab_fr['<eos>']]
                     
        return torch.tensor(src_tokens), torch.tensor(trg_tokens)

# Hàm Collate để xử lý Batch (Padding)
def collate_fn(batch, pad_idx):
    src_batch, trg_batch = [], []
    for src_item, trg_item in batch:
        src_batch.append(src_item)
        trg_batch.append(trg_item)
    
    # Padding (câu ngắn sẽ được thêm số 1 (pad_idx) vào cho bằng câu dài)
    src_batch = pad_sequence(src_batch, padding_value=pad_idx)
    trg_batch = pad_sequence(trg_batch, padding_value=pad_idx)
    
    return src_batch, trg_batch