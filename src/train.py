import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader

# Import với prefix 'src.' khi chạy từ thư mục gốc
from src.vocab import build_vocabulary, tokenize_en, tokenize_fr
from src.dataset import Multi30kDataset, collate_fn
from src.models.seq2seq import Encoder, Decoder, Seq2Seq

# 1. Cấu hình thiết bị
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

# 2. Đường dẫn file (đã đúng với './data' khi chạy từ root)
train_en = './data/train.en'
train_fr = './data/train.fr'
test_en = './data/test_2018_flickr.en' 
test_fr = './data/test_2018_flickr.fr'

# 3. Xây dựng từ vựng
print("Đang xây dựng từ vựng...")
vocab_en = build_vocabulary(train_en, tokenize_en)
vocab_fr = build_vocabulary(train_fr, tokenize_fr)

# 4. Tạo DataLoader
pad_idx = vocab_en['<pad>']
def collate_wrapper(batch):
    return collate_fn(batch, pad_idx)

train_dataset = Multi30kDataset(train_en, train_fr, vocab_en, vocab_fr, tokenize_en, tokenize_fr)
train_loader = DataLoader(train_dataset, batch_size=32, collate_fn=collate_wrapper)

# 5. Khởi tạo Model
INPUT_DIM = len(vocab_en)
OUTPUT_DIM = len(vocab_fr)
ENC_EMB_DIM = 256
DEC_EMB_DIM = 256
HID_DIM = 512
N_LAYERS = 2
DROPOUT = 0.5

enc = Encoder(INPUT_DIM, ENC_EMB_DIM, HID_DIM, N_LAYERS, DROPOUT)
dec = Decoder(OUTPUT_DIM, DEC_EMB_DIM, HID_DIM, N_LAYERS, DROPOUT)
model = Seq2Seq(enc, dec, device).to(device)

# 6. Optimizer & Loss
optimizer = optim.Adam(model.parameters(), lr=0.001)
criterion = nn.CrossEntropyLoss(ignore_index=pad_idx)

# 7. Vòng lặp Training (Demo ngắn gọn)
print("Bắt đầu train...")
for epoch in range(10):
    model.train()
    epoch_loss = 0
    for src, trg in train_loader:
        src, trg = src.to(device), trg.to(device)
        
        optimizer.zero_grad()
        output = model(src, trg)
        
        # Reshape để tính loss
        output_dim = output.shape[-1]
        output = output[1:].view(-1, output_dim)
        trg = trg[1:].view(-1)
        
        loss = criterion(output, trg)
        loss.backward()
        optimizer.step()
        
        epoch_loss += loss.item()
        
    print(f'Epoch: {epoch+1}, Loss: {epoch_loss / len(train_loader):.4f}')
    
    # Lưu model
    torch.save(model.state_dict(), f'src/models/checkpoint_epoch_{epoch}.pth')