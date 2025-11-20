import torch

# Đường dẫn đến file checkpoint bạn vừa train xong
path = 'src/models/checkpoint_epoch_0.pth' 

try:
    # Load file
    checkpoint = torch.load(path)
    
    # In ra thông báo thành công
    print("✅ Đã mở file thành công!")
    print("File này chứa các layer sau:")
    
    # In ra tên các lớp (layer) bên trong để xem
    for key in checkpoint.keys():
        print(f"- {key}: {checkpoint[key].shape}")
        
except FileNotFoundError:
    print("❌ Chưa tìm thấy file. Bạn phải đợi train xong ít nhất 1 epoch nhé!")