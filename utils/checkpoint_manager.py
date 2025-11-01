import torch
import os
import time

class CheckpointManager:
    def __init__(self, checkpoint_dir='checkpoints'):
        self.checkpoint_dir = checkpoint_dir
        os.makedirs(checkpoint_dir, exist_ok=True)
        
    def save_checkpoint(self, model, optimizer, epoch, batch_idx, loss, accuracy, strategy_name):
        """Save training checkpoint"""
        checkpoint = {
            'epoch': epoch,
            'batch_idx': batch_idx,
            'model_state_dict': model.state_dict(),
            'optimizer_state_dict': optimizer.state_dict(),
            'loss': loss,
            'accuracy': accuracy,
            'strategy': strategy_name,
            'timestamp': time.time()
        }
        
        filename = f"{strategy_name}_epoch_{epoch}_batch_{batch_idx}.pth"
        filepath = os.path.join(self.checkpoint_dir, filename)
        
        torch.save(checkpoint, filepath)
        return filepath
        
    def load_latest_checkpoint(self, strategy_name):
        """Load the latest checkpoint for a strategy"""
        checkpoints = [f for f in os.listdir(self.checkpoint_dir) 
                      if f.startswith(strategy_name) and f.endswith('.pth')]
        
        if not checkpoints:
            return None
            
        # Sort by creation time and get latest
        checkpoints.sort(key=lambda x: os.path.getctime(os.path.join(self.checkpoint_dir, x)))
        latest_checkpoint = checkpoints[-1]
        
        return torch.load(os.path.join(self.checkpoint_dir, latest_checkpoint))
        
    def get_checkpoint_count(self, strategy_name):
        """Count how many checkpoints were created for a strategy"""
        checkpoints = [f for f in os.listdir(self.checkpoint_dir) 
                      if f.startswith(strategy_name) and f.endswith('.pth')]
        return len(checkpoints)
        
    def clear_checkpoints(self, strategy_name):
        """Clear all checkpoints for a strategy"""
        checkpoints = [f for f in os.listdir(self.checkpoint_dir) 
                      if f.startswith(strategy_name) and f.endswith('.pth')]
        for checkpoint_file in checkpoints:
            os.remove(os.path.join(self.checkpoint_dir, checkpoint_file))