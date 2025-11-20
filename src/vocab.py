import torch
import spacy
from torchtext.data.utils import get_tokenizer
from torchtext.vocab import build_vocab_from_iterator

# Tải tokenizer
spacy_en = spacy.load("en_core_web_sm")
spacy_fr = spacy.load("fr_core_news_sm")

def tokenize_en(text):
    return [tok.text for tok in spacy_en.tokenizer(text)]

def tokenize_fr(text):
    return [tok.text for tok in spacy_fr.tokenizer(text)]

def yield_tokens(file_path, tokenizer):
    with open(file_path, encoding='utf-8') as f:
        for line in f:
            yield tokenizer(line.strip())

def build_vocabulary(file_path, tokenizer_func):
    # Thêm các token đặc biệt
    special_symbols = ['<unk>', '<pad>', '<sos>', '<eos>']
    
    vocab = build_vocab_from_iterator(
        yield_tokens(file_path, tokenizer_func),
        min_freq=2, # Chỉ lấy từ xuất hiện ít nhất 2 lần
        specials=special_symbols,
        special_first=True
    )
    vocab.set_default_index(vocab['<unk>'])
    return vocab