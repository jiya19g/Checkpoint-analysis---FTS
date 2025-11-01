from .base_strategy import CheckpointStrategy
import time

class TimeBasedStrategy(CheckpointStrategy):
    def __init__(self, interval_seconds=60):
        super().__init__("time_based")
        self.interval_seconds = interval_seconds
        self.last_checkpoint_time = time.time()
        
    def should_checkpoint(self, training_state):
        current_time = time.time()
        if current_time - self.last_checkpoint_time >= self.interval_seconds:
            return True
        return False
        
    def update_after_checkpoint(self, training_state):
        super().update_after_checkpoint(training_state)
        self.last_checkpoint_time = time.time()
        
    def reset(self):
        super().reset()
        self.last_checkpoint_time = time.time()