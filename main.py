import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import datasets, transforms
from torch.utils.data import DataLoader
import time
import os
import random
import json
from datetime import datetime
import shutil

from utils.checkpoint_manager import CheckpointManager

# Set random seeds for reproducibility
torch.manual_seed(42)
random.seed(42)

# Create directories
os.makedirs('checkpoints', exist_ok=True)
os.makedirs('results', exist_ok=True)

# Simple Neural Network for MNIST
class SimpleNN(nn.Module):
    def __init__(self):
        super(SimpleNN, self).__init__()
        self.fc1 = nn.Linear(784, 128)
        self.fc2 = nn.Linear(128, 64)
        self.fc3 = nn.Linear(64, 10)
        self.relu = nn.ReLU()
        
    def forward(self, x):
        x = x.view(x.size(0), -1)  # Flatten
        x = self.relu(self.fc1(x))
        x = self.relu(self.fc2(x))
        x = self.fc3(x)
        return x

def calculate_accuracy(outputs, labels):
    _, predicted = torch.max(outputs.data, 1)
    correct = (predicted == labels).sum().item()
    return correct / labels.size(0)

def generate_failure_points(total_epochs=3, batches_per_epoch=938, num_failures=6):
    """Generate fixed failure points at progress milestones"""
    failure_points = []
    
    # More frequent failures throughout training
    progress_points = [0.15, 0.30, 0.45, 0.60, 0.75, 0.90]
    
    for progress in progress_points:
        total_point = int(total_epochs * batches_per_epoch * progress)
        epoch = total_point // batches_per_epoch
        batch = total_point % batches_per_epoch
        failure_points.append((epoch, batch))
    
    print(f"Generated {len(failure_points)} failure points at progress milestones")
    for i, (epoch, batch) in enumerate(failure_points):
        progress = (epoch * batches_per_epoch + batch) / (total_epochs * batches_per_epoch) * 100
        print(f"  Failure {i+1}: Epoch {epoch}, Batch {batch} ({progress:.1f}% of training)")
    
    return failure_points

def train_with_controlled_failures(strategy, failure_points, total_epochs=3):
    """Train model with controlled failures at fixed points"""
    
    # Setup
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    
    # Load MNIST dataset
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.1307,), (0.3081,))
    ])
    
    train_dataset = datasets.MNIST('./data', train=True, download=True, transform=transform)
    train_loader = DataLoader(train_dataset, batch_size=64, shuffle=True)
    batches_per_epoch = len(train_loader)
    
    # Initialize model and optimizer
    model = SimpleNN().to(device)
    optimizer = optim.Adam(model.parameters(), lr=0.001)
    criterion = nn.CrossEntropyLoss()
    
    # Training state tracking
    checkpoint_manager = CheckpointManager()
    metrics = {
        'checkpoints_created': 0,
        'failures_triggered': 0,
        'progress_lost_batches': 0,
        'total_training_time': 0,
        'total_checkpoint_time': 0,
        'total_recovery_time': 0,
        'failure_details': []
    }
    
    strategy.reset()
    failure_point_index = 0
    start_time = time.time()
    
    print(f"Starting training with {strategy.name} strategy...")
    
    # Training loop
    for epoch in range(total_epochs):
        epoch_start_time = time.time()
        
        for batch_idx, (data, target) in enumerate(train_loader):
            data, target = data.to(device), target.to(device)
            
            # Training step
            optimizer.zero_grad()
            output = model(data)
            loss = criterion(output, target)
            loss.backward()
            optimizer.step()
            
            accuracy = calculate_accuracy(output, target)
            
            # Current training state
            training_state = {
                'epoch': epoch,
                'batch_idx': batch_idx,
                'current_loss': loss.item(),
                'current_accuracy': accuracy,
                'total_batches': len(train_loader)
            }
            
            # Check if we should checkpoint
            if strategy.should_checkpoint(training_state):
                checkpoint_start = time.time()
                checkpoint_path = checkpoint_manager.save_checkpoint(
                    model, optimizer, epoch, batch_idx, 
                    loss.item(), accuracy, strategy.name
                )
                checkpoint_time = time.time() - checkpoint_start
                
                metrics['total_checkpoint_time'] += checkpoint_time
                metrics['checkpoints_created'] += 1
                strategy.update_after_checkpoint(training_state)
                
                print(f"  [CHECKPOINT] at epoch {epoch}, batch {batch_idx}, loss: {loss.item():.4f}")
            
            # CONTROLLED FAILURE: Check if this is a pre-defined failure point
            current_point = (epoch, batch_idx)
            if (failure_point_index < len(failure_points) and 
                current_point == failure_points[failure_point_index]):
                
                print(f"[FAILURE] CONTROLLED FAILURE at epoch {epoch}, batch {batch_idx}!")
                metrics['failures_triggered'] += 1
                
                # Try to recover from latest checkpoint
                recovery_start = time.time()
                latest_checkpoint = checkpoint_manager.load_latest_checkpoint(strategy.name)
                
                failure_detail = {
                    'failure_point': (epoch, batch_idx),
                    'recovered_from': None,
                    'progress_lost': 0,
                    'recovery_time': 0
                }
                
                if latest_checkpoint:
                    model.load_state_dict(latest_checkpoint['model_state_dict'])
                    optimizer.load_state_dict(latest_checkpoint['optimizer_state_dict'])
                    recovered_epoch = latest_checkpoint['epoch']
                    recovered_batch = latest_checkpoint['batch_idx']
                    
                    progress_lost = ((epoch - recovered_epoch) * batches_per_epoch + 
                                   (batch_idx - recovered_batch))
                    metrics['progress_lost_batches'] += progress_lost
                    
                    recovery_time = time.time() - recovery_start
                    metrics['total_recovery_time'] += recovery_time
                    
                    failure_detail['recovered_from'] = (recovered_epoch, recovered_batch)
                    failure_detail['progress_lost'] = progress_lost
                    failure_detail['recovery_time'] = recovery_time
                    
                    print(f"  [RECOVER] Recovered from epoch {recovered_epoch}, batch {recovered_batch}")
                    print(f"  [LOST] Lost progress: {progress_lost} batches")
                    print(f"  [TIME] Recovery time: {recovery_time:.2f}s")
                    
                    # Continue from recovered state
                    epoch = recovered_epoch
                    batch_idx = recovered_batch
                    # Don't break - continue from this point in the same epoch
                else:
                    print("  [ERROR] No checkpoint available! Starting from scratch...")
                    progress_lost = (epoch * batches_per_epoch + batch_idx)
                    metrics['progress_lost_batches'] += progress_lost
                    recovery_time = time.time() - recovery_start
                    metrics['total_recovery_time'] += recovery_time
                    
                    failure_detail['progress_lost'] = progress_lost
                    failure_detail['recovery_time'] = recovery_time
                    
                    epoch = 0
                    batch_idx = -1  # Will be incremented to 0 at next loop
                    break
                    
                                    
                metrics['failure_details'].append(failure_detail)
                failure_point_index += 1
        
        epoch_time = time.time() - epoch_start_time
        print(f"[DONE] Epoch {epoch} completed in {epoch_time:.2f}s")
    
    # Calculate final metrics
    metrics['total_training_time'] = time.time() - start_time
    metrics['avg_checkpoint_time'] = (metrics['total_checkpoint_time'] / 
                                    metrics['checkpoints_created'] if metrics['checkpoints_created'] > 0 else 0)
    metrics['avg_recovery_time'] = (metrics['total_recovery_time'] / 
                                  metrics['failures_triggered'] if metrics['failures_triggered'] > 0 else 0)
    
    return metrics

def analyze_comparative_results(results, failure_points):
    """Analyze which strategy handled the controlled failures best"""
    print(f"\n{'='*60}")
    print("COMPARATIVE ANALYSIS")
    print(f"{'='*60}")
    print(f"All strategies experienced {len(failure_points)} failures at the same points")
    
    best_strategy = None
    best_score = float('inf')
    
    print(f"\n{'Strategy':<15} {'Progress Lost':<15} {'Training Time':<15} {'Checkpoints':<12} {'Score':<10}")
    print(f"{'-'*70}")
    
    for strategy_name, metrics in results.items():
        # Score = progress lost (weighted heavily) + time penalty
        checkpoint_overhead_penalty = metrics['checkpoints_created'] * 0.5
        time_penalty = metrics['total_training_time'] / 20
        score = (metrics['progress_lost_batches'] * 3) + checkpoint_overhead_penalty + time_penalty
        
        print(f"{strategy_name:<15} {metrics['progress_lost_batches']:<15} {metrics['total_training_time']:<15.2f} {metrics['checkpoints_created']:<12} {score:<10.2f}")
        
        if score < best_score:
            best_score = score
            best_strategy = strategy_name
    
    print(f"\nBEST STRATEGY: {best_strategy}")
    print(f"Evaluation: Lower score = better (progress lost * 2 + time/10)")
    
    # Detailed analysis
    print(f"\nDetailed Failure Analysis:")
    for i, failure_point in enumerate(failure_points):
        print(f"\nFailure {i+1} at Epoch {failure_point[0]}, Batch {failure_point[1]}:")
        for strategy_name, metrics in results.items():
            if i < len(metrics['failure_details']):
                detail = metrics['failure_details'][i]
                if detail['recovered_from']:
                    print(f"  {strategy_name}: Recovered from Epoch {detail['recovered_from'][0]}, "
                          f"Batch {detail['recovered_from'][1]} (Lost {detail['progress_lost']} batches)")

def main():
    # Clear old checkpoints
    checkpoint_manager = CheckpointManager()
    for strategy_name in ['time_based', 'progress_based', 'milestone_based']:
        checkpoint_manager.clear_checkpoints(strategy_name)
    print("[CLEAN] Cleared old checkpoint files")
    
    # Initialize strategies
    from strategies.time_based import TimeBasedStrategy
    from strategies.progress_based import ProgressBasedStrategy
    from strategies.milestone_based import MilestoneBasedStrategy
    
    strategies = {
        'time_based': TimeBasedStrategy(interval_seconds=5),
        'progress_based': ProgressBasedStrategy(improvement_threshold=0.05),
        'milestone_based': MilestoneBasedStrategy(batches_interval=30)
    }
    
    # Generate CONSISTENT failure points for all strategies
    failure_points = generate_failure_points(total_epochs=3, num_failures=4)
    
    all_results = {}
    
    # Test each strategy with the SAME failure points
    for strategy_name, strategy in strategies.items():
        print(f"\n{'='*60}")
        print(f"Testing {strategy_name} strategy...")
        print(f"{'='*60}")
        
        metrics = train_with_controlled_failures(
            strategy=strategy,
            failure_points=failure_points,
            total_epochs=3
        )
        
        all_results[strategy_name] = metrics
        
        print(f"\nResults for {strategy_name}:")
        print(f"  Checkpoints created: {metrics['checkpoints_created']}")
        print(f"  Failures triggered: {metrics['failures_triggered']}")
        print(f"  Total progress lost: {metrics['progress_lost_batches']} batches")
        print(f"  Total training time: {metrics['total_training_time']:.2f}s")
        print(f"  Total checkpoint time: {metrics['total_checkpoint_time']:.2f}s")
        print(f"  Total recovery time: {metrics['total_recovery_time']:.2f}s")
    
    # Save results
    results_file = f"results/controlled_experiment_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
    with open(results_file, 'w') as f:
        json.dump(all_results, f, indent=2)
    
    print(f"\n[SUCCESS] Controlled experiment complete! Results saved to {results_file}")
    
    # Analyze results
    analyze_comparative_results(all_results, failure_points)

if __name__ == "__main__":
    main()
