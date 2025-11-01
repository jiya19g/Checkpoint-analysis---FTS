from .base_strategy import CheckpointStrategy

class MilestoneBasedStrategy(CheckpointStrategy):
    def __init__(self, batches_interval=50, epochs_interval=1):
        super().__init__("milestone_based")
        self.batches_interval = batches_interval
        self.epochs_interval = epochs_interval
        
    def should_checkpoint(self, training_state):
        batch_idx = training_state['batch_idx']
        epoch = training_state['epoch']
        
        # Checkpoint at batch milestones
        if batch_idx % self.batches_interval == 0:
            return True
            
        # Checkpoint at epoch milestones  
        if epoch % self.epochs_interval == 0 and batch_idx == 0:
            return True
            
        return False