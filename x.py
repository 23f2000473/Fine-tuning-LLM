import torch
print(torch.__version__)
print(torch.cuda.is_available())  # Should be True for GPU install
print(torch.cuda.get_device_name(0))  # Your GPU name

