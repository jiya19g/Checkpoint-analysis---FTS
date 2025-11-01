from abc import ABC, abstractmethod

class CheckpointStrategy(ABC):
    def __init__(self, name):
        self.name = name
        self.checkpoint_count = 0
        
    @abstractmethod
    def should_checkpoint(self, training_state):
        """Return True if checkpoint should be created"""
        pass
        
    def update_after_checkpoint(self, training_state):
        """Update internal state after checkpoint is created"""
        self.checkpoint_count += 1
        
    def reset(self):
        """Reset strategy state for new experiment"""
        self.checkpoint_count = 0