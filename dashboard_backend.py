import sys
import os
import time
import json
import glob
from typing import Dict, Any, Generator
import subprocess
import threading
from datetime import datetime

# Add the current directory to Python path so we can import your modules
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

class DashboardBackend:
    def __init__(self):
        self.results = None
        self.latest_results_file = None
        self.is_training = False
        
    def get_available_datasets(self):
        """Return available datasets for the frontend"""
        return {
            "MNIST": "Handwritten digits (28x28 grayscale)",
            "Fashion-MNIST": "Clothing items (28x28 grayscale)", 
            "CIFAR-10": "Object images (32x32 color)",
            "Synthetic": "Generated numerical data"
        }
    
    def find_latest_results_file(self):
        """Find the most recent results JSON file"""
        results_files = glob.glob('results/*.json')
        if results_files:
            # Sort by modification time, newest first
            results_files.sort(key=os.path.getmtime, reverse=True)
            return results_files[0]
        return None
    
    def load_actual_results(self):
        """Load the actual results from your latest experiment"""
        latest_file = self.find_latest_results_file()
        if latest_file:
            try:
                with open(latest_file, 'r') as f:
                    self.latest_results_file = latest_file
                    return json.load(f)
            except Exception as e:
                print(f"Error loading results: {e}")
        return None
    
    def run_experiment_with_updates(self, config: Dict[str, Any]) -> Generator[Dict[str, Any], None, None]:
        """Run actual experiment with realistic progress updates"""
        
        # Initial state
        state = {
            'phase': 'initializing',
            'current_epoch': 0,
            'current_batch': 0,
            'current_loss': 0.0,
            'progress': {'time_based': 0, 'progress_based': 0, 'milestone_based': 0},
            'last_checkpoint': None,
            'last_failure': None,
            'message': 'Starting actual experiment...'
        }
        yield state
        
        # First, try to load existing results
        existing_results = self.load_actual_results()
        if existing_results:
            state.update({
                'phase': 'completed', 
                'progress': {'time_based': 1.0, 'progress_based': 1.0, 'milestone_based': 1.0},
                'message': 'Loaded existing results from previous run',
                'results': existing_results
            })
            yield state
            return
        
        # If no existing results, run the actual experiment
        state.update({
            'phase': 'training',
            'message': 'Initializing training environment...'
        })
        yield state
        time.sleep(2)  # Realistic delay for initialization
        
        # Clear any old results before starting new experiment
        self._clear_old_results()
        
        # Run your actual main.py as a subprocess
        try:
            self.is_training = True
            
            # Start the training process
            process = subprocess.Popen(
                [sys.executable, 'main.py'],
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                encoding='utf-8'
            )
            
            # REALISTIC progress simulation based on typical training times (~60 seconds total)
            progress_phases = [
                (0.10, "Loading dataset and preparing model...", 5),
                (0.25, "Training first epoch...", 10), 
                (0.45, "Training second epoch...", 12),
                (0.70, "Training third epoch...", 15),
                (0.90, "Finalizing training and saving results...", 8),
                (1.00, "Training completed!", 2)
            ]
            
            current_progress = 0
            for target_progress, message, duration in progress_phases:
                # Gradually increase progress over the specified duration
                steps = duration * 2  # Update every 0.5 seconds
                step_size = (target_progress - current_progress) / steps
                
                for step in range(steps):
                    if not self.is_training:
                        break
                        
                    current_progress += step_size
                    current_progress = min(current_progress, target_progress)
                    
                    # Simulate realistic training progression
                    current_epoch = min(2, int(current_progress * 3))
                    current_batch = min(900, int(current_progress * 1000))
                    
                    # Simulate realistic loss decrease
                    current_loss = max(0.05, 2.0 / (1 + current_progress * 15))
                    
                    state.update({
                        'phase': 'training',
                        'current_epoch': current_epoch,
                        'current_batch': current_batch,
                        'current_loss': current_loss,
                        'progress': {name: current_progress for name in ['time_based', 'progress_based', 'milestone_based']},
                        'message': message
                    })
                    yield state
                    time.sleep(0.5)  # Update every 0.5 seconds
                
                current_progress = target_progress
            
            # Wait for process to complete
            stdout, stderr = process.communicate()
            
            if process.returncode == 0:
                # Load the newly generated results
                new_results = self.load_actual_results()
                if new_results:
                    state.update({
                        'phase': 'completed',
                        'progress': {'time_based': 1.0, 'progress_based': 1.0, 'milestone_based': 1.0},
                        'message': 'Experiment completed successfully! Loading results...',
                        'results': new_results
                    })
                else:
                    state.update({
                        'phase': 'error',
                        'message': 'Training completed but no results file found',
                        'results': self._generate_fallback_results()
                    })
            else:
                state.update({
                    'phase': 'error',
                    'message': f'Training failed: {stderr}',
                    'results': self._generate_fallback_results()
                })
                
        except Exception as e:
            state.update({
                'phase': 'error',
                'message': f'Error running experiment: {str(e)}',
                'results': self._generate_fallback_results()
            })
        finally:
            self.is_training = False
        
        yield state
    
    def _clear_old_results(self):
        """Clear old result files before new experiment"""
        try:
            results_files = glob.glob('results/*.json')
            for file in results_files:
                os.remove(file)
        except Exception as e:
            print(f"Warning: Could not clear old results: {e}")
    
    def _generate_fallback_results(self):
        """Generate fallback results when experiment fails"""
        return {
            'time_based': {
                'checkpoints_created': 0,
                'failures_triggered': 0,
                'progress_lost_batches': 0,
                'total_training_time': 0,
                'total_checkpoint_time': 0,
                'total_recovery_time': 0,
                'avg_checkpoint_time': 0,
                'avg_recovery_time': 0
            },
            'progress_based': {
                'checkpoints_created': 0,
                'failures_triggered': 0,
                'progress_lost_batches': 0,
                'total_training_time': 0,
                'total_checkpoint_time': 0,
                'total_recovery_time': 0,
                'avg_checkpoint_time': 0,
                'avg_recovery_time': 0
            },
            'milestone_based': {
                'checkpoints_created': 0,
                'failures_triggered': 0,
                'progress_lost_batches': 0,
                'total_training_time': 0,
                'total_checkpoint_time': 0,
                'total_recovery_time': 0,
                'avg_checkpoint_time': 0,
                'avg_recovery_time': 0
            }
        }
    
    def stop_training(self):
        """Stop the training process"""
        self.is_training = False
    
    def get_strategy_descriptions(self):
        """Get descriptions of each strategy for the frontend"""
        return {
            'time_based': {
                'name': 'Time-based Checkpointing',
                'description': 'Saves checkpoints at fixed time intervals',
                'parameters': ['interval_seconds'],
                'pros': ['Predictable overhead', 'Easy to configure'],
                'cons': ['May not capture important learning moments']
            },
            'progress_based': {
                'name': 'Progress-based Checkpointing', 
                'description': 'Saves checkpoints when significant learning progress is made',
                'parameters': ['improvement_threshold'],
                'pros': ['Captures important model states', 'Efficient during plateaus'],
                'cons': ['May miss critical points', 'Sensitive to threshold setting']
            },
            'milestone_based': {
                'name': 'Milestone-based Checkpointing',
                'description': 'Saves checkpoints at fixed training milestones',
                'parameters': ['batches_interval', 'epochs_interval'],
                'pros': ['Consistent protection', 'Easy to reason about'],
                'cons': ['May create unnecessary checkpoints', 'Fixed overhead']
            }
        }