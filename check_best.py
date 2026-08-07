import torch
c = torch.load('/root/stjohn_ddpm/checkpoints_linear/best_model_linear.pt', map_location='cpu', weights_only=False)
print('epoch:', c['epoch'])
print('val_loss:', c['val_loss'])
