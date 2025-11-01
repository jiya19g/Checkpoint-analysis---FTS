from .base_strategy import CheckpointStrategy

class ProgressBasedStrategy(CheckpointStrategy):
    def __init__(self, improvement_threshold=0.05):
        super().__init__("progress_based")
        self.improvement_threshold = improvement_threshold
        self.best_loss = float('inf')
        
    def should_checkpoint(self, training_state):
        current_loss = training_state['current_loss']
        
        # Check if loss improved significantly
        if current_loss < self.best_loss * (1 - self.improvement_threshold):
            return True
        return False
        
    def update_after_checkpoint(self, training_state):
        super().update_after_checkpoint(training_state)
        self.best_loss = training_state['current_loss']
        
    def reset(self):
        super().reset()
        self.best_loss = float('inf')