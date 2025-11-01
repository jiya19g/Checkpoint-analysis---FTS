import streamlit as st
import pandas as pd
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
import time
import json
from datetime import datetime
import tempfile
import os

from dashboard_backend import DashboardBackend

# Page configuration
# Page configuration
st.set_page_config(
    page_title="Checkpoint Strategy Analyzer",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for professional styling - COLOR CUSTOMIZATION
st.markdown("""
<style>
    /* Main header */
    .main-header {
        font-size: 2.5rem;
        color: #2E86AB;  /* Changed to blue */
        text-align: center;
        margin-bottom: 2rem;
        font-weight: 600;
    }
    
    /* Sidebar styling */
    .css-1d391kg, .css-1lcbmhc {
        background-color: #F8F9FA;
    }
    
    /* Metric cards */
    .metric-card {
        background-color: white;
        padding: 1rem;
        border-radius: 8px;
        box-shadow: 0 2px 4px rgba(0,0,0,0.1);
        border-left: 4px solid #2E86AB;  /* Changed to blue */
    }
    
    /* Strategy cards */
    .strategy-card {
        background-color: #f0f8ff;  /* Light blue background */
        padding: 1.5rem;
        border-radius: 10px;
        margin: 0.5rem 0;
        border: 1px solid #B3E0FF;  /* Light blue border */
    }
    
    /* Status colors */
    .status-running { color: #FF6B35; font-weight: 600; }  /* Orange */
    .status-completed { color: #28A745; font-weight: 600; } /* Green */
    .status-error { color: #DC3545; font-weight: 600; }    /* Red */
    
    /* Info boxes - UPDATED FOR BETTER VISIBILITY */
    .info-box {
        background-color: #E3F2FD;  /* Darker blue for better contrast */
        padding: 1.5rem;
        border-radius: 10px;
        border-left: 4px solid #1565C0;  /* Darker blue accent */
        margin-bottom: 1rem;
        color: #1A237E;  /* Dark blue text for better readability */
    }
    
    .info-box h4 {
        color: #0D47A1;  /* Even darker blue for headers */
        margin-top: 0;
    }
    
    .info-box p {
        color: #1A237E;  /* Dark blue text */
        line-height: 1.6;
    }
    
    .progress-info {
        background-color: #FFF3CD;  /* Light yellow */
        padding: 1rem;
        border-radius: 8px;
        border-left: 4px solid #FFC107;  /* Yellow accent */
        margin-bottom: 1rem;
    }
    
    /* Button styling */
    .stButton>button {
        background-color: #2E86AB;
        color: white;
        border: none;
        border-radius: 5px;
        padding: 0.5rem 1rem;
    }
    
    .stButton>button:hover {
        background-color: #1B5E7A;
        color: white;
    }
    
    /* Slider styling */
    .stSlider>div>div>div {
        background-color: #2E86AB;
    }
    
    /* Selectbox styling */
    .stSelectbox>div>div>div {
        border-color: #2E86AB;
    }
    
    /* Expander styling */
    .streamlit-expanderHeader {
        background-color: #F0F8FF;
        border-color: #B3E0FF;
    }
</style>
""", unsafe_allow_html=True)

class CheckpointDashboard:
    def __init__(self):
        self.backend = DashboardBackend()
        self.results = None
        
    def render_sidebar(self):
        """Render the configuration sidebar"""
        st.sidebar.title("Experiment Configuration")
        
        # Dataset selection
        st.sidebar.subheader("Dataset Settings")
        datasets = self.backend.get_available_datasets()
        
        selected_dataset = st.sidebar.selectbox(
            "Select Dataset",
            options=list(datasets.keys()),
            help="Choose the dataset for training"
        )
        
        # Show dataset info
        with st.sidebar.expander("Dataset Info"):
            st.write(datasets[selected_dataset])
        
        # Training parameters
        st.sidebar.subheader("Training Parameters")
        epochs = st.sidebar.slider("Training Epochs", 1, 10, 3)
        batch_size = st.sidebar.slider("Batch Size", 32, 256, 64)
        failure_points = st.sidebar.slider("Failure Points", 2, 10, 6)
        
        # Strategy parameters
        st.sidebar.subheader("Strategy Parameters")
        
        time_interval = st.sidebar.slider("Time Interval (seconds)", 5, 60, 10)
        progress_threshold = st.sidebar.slider("Progress Threshold (%)", 1, 20, 5)
        milestone_interval = st.sidebar.slider("Milestone Batch Interval", 10, 200, 50)
        
        # Start button
        if st.sidebar.button("Start Experiment", type="primary", use_container_width=True):
            return {
                'dataset': selected_dataset,
                'epochs': epochs,
                'batch_size': batch_size,
                'failure_points': failure_points,
                'time_interval': time_interval,
                'progress_threshold': progress_threshold / 100.0,
                'milestone_interval': milestone_interval
            }
        
        return None
    
    def render_execution_dashboard(self, experiment_config):
        """Render the execution dashboard - SIMPLE version"""
        st.header("Experiment Execution")
        
        # Simple status indicator
        st.subheader("Status")
        status_container = st.empty()
        
        # Run experiment
        for update in self.backend.run_experiment_with_updates(experiment_config):
            # Keep it simple - only show training in progress until results are ready
            with status_container.container():
                if update['phase'] == 'completed' and 'results' in update:
                    # Only show completed when we actually have results
                    st.success("✅ Training completed successfully!")
                    self.results = update['results']
                    break
                else:
                    # Show training in progress for everything else
                    st.info("🔄 Training in progress...")
            
            # Small delay to prevent flickering
            time.sleep(0.1)
        
        # Show results
        if self.results:
            st.success("**Real training data loaded successfully!**")
            
            # Show which file was loaded
            if hasattr(self.backend, 'latest_results_file') and self.backend.latest_results_file:
                st.info(f"📁 **Results source:** `{self.backend.latest_results_file}`")
            
            self.render_results()
    
    def render_results(self):
        """Render results visualization with actual data"""
        st.header("Experiment Results")
        
        if not self.results:
            st.warning("No results available. Run an experiment first.")
            return
        
        # Performance comparison
        st.subheader("Strategy Performance Comparison")
        
        # Create comprehensive comparison
        col1, col2, col3 = st.columns(3)
        
        with col1:
            # Progress Lost comparison
            progress_data = []
            for strategy, data in self.results.items():
                progress_data.append({
                    'Strategy': strategy.replace('_', ' ').title(),
                    'Progress Lost': data.get('progress_lost_batches', 0),
                    'Checkpoints': data.get('checkpoints_created', 0)
                })
            
            df_progress = pd.DataFrame(progress_data)
            fig_progress = px.bar(df_progress, x='Strategy', y='Progress Lost', 
                                 title='Total Progress Lost (Lower is Better)',
                                 color='Strategy')
            st.plotly_chart(fig_progress, use_container_width=True)
        
        with col2:
            # Average loss per failure (BETTER METRIC)
            efficiency_data = []
            for strategy, data in self.results.items():
                failures = data.get('failures_triggered', data.get('failures_simulated', 1))
                avg_loss_per_failure = data.get('progress_lost_batches', 0) / max(failures, 1)
                efficiency_data.append({
                    'Strategy': strategy.replace('_', ' ').title(),
                    'Avg Loss per Failure': avg_loss_per_failure
                })
            
            df_efficiency = pd.DataFrame(efficiency_data)
            fig_efficiency = px.bar(df_efficiency, x='Strategy', y='Avg Loss per Failure',
                                   title='Average Loss per Failure (Lower is Better)',
                                   color='Strategy')
            st.plotly_chart(fig_efficiency, use_container_width=True)
        
        with col3:
            # Checkpoint efficiency
            checkpoint_data = []
            for strategy, data in self.results.items():
                checkpoint_data.append({
                    'Strategy': strategy.replace('_', ' ').title(),
                    'Checkpoints Created': data.get('checkpoints_created', 0),
                    'Checkpoint Time': data.get('total_checkpoint_time', 0)
                })
            
            df_checkpoints = pd.DataFrame(checkpoint_data)
            fig_checkpoints = px.bar(df_checkpoints, x='Strategy', y=['Checkpoints Created', 'Checkpoint Time'],
                                   title='Checkpoint Overhead', barmode='group')
            st.plotly_chart(fig_checkpoints, use_container_width=True)
        
        # Detailed metrics table
        st.subheader("Detailed Metrics")
        metrics_data = []
        for strategy, data in self.results.items():
            failures = data.get('failures_triggered', data.get('failures_simulated', 1))
            avg_loss_per_failure = data.get('progress_lost_batches', 0) / max(failures, 1)
            
            metrics_data.append({
                'Strategy': strategy.replace('_', ' ').title(),
                'Checkpoints Created': data.get('checkpoints_created', 0),
                'Failures Experienced': failures,
                'Total Progress Lost': data.get('progress_lost_batches', 0),
                'Avg Loss per Failure': f"{avg_loss_per_failure:.1f} batches",
                'Total Training Time (s)': f"{data.get('total_training_time', 0):.2f}",
                'Checkpoint Overhead (s)': f"{data.get('total_checkpoint_time', 0):.2f}",
                'Recovery Time (s)': f"{data.get('total_recovery_time', 0):.2f}"
            })
        
        df_metrics = pd.DataFrame(metrics_data)
        st.dataframe(df_metrics, use_container_width=True)
        
        # Strategy recommendations
        st.subheader("Strategy Analysis")
        self._render_strategy_analysis()
        
        # Export options
        st.subheader("Export Results")
        self._render_export_options()

    def _render_strategy_analysis(self):
        """Render ACCURATE strategy analysis and recommendations"""
        if not self.results:
            return
        
        # Calculate meaningful performance metrics
        strategy_performance = {}
        for strategy, data in self.results.items():
            progress_lost = data.get('progress_lost_batches', 0)
            failures = data.get('failures_triggered', data.get('failures_simulated', 1))
            checkpoints = data.get('checkpoints_created', 1)
            
            # Key metrics that actually matter
            avg_loss_per_failure = progress_lost / max(failures, 1)
            protection_score = 100 * (1 - (progress_lost / (failures * 300)))  # Scale based on typical loss
            protection_score = max(0, min(100, protection_score))  # Clamp to 0-100
            
            strategy_performance[strategy] = {
                'progress_lost': progress_lost,
                'checkpoints': checkpoints,
                'failures': failures,
                'avg_loss_per_failure': avg_loss_per_failure,
                'protection_score': protection_score,
                'training_time': data.get('total_training_time', 0)
            }
        
        # Find best and worst based on protection score
        best_strategy = max(strategy_performance.items(), 
                           key=lambda x: x[1]['protection_score'])
        worst_strategy = min(strategy_performance.items(), 
                            key=lambda x: x[1]['protection_score'])
        
        st.subheader("Performance Summary")
        
        col1, col2 = st.columns(2)
        
        with col1:
            st.success(f"**🏆 Best Performer**: {best_strategy[0].replace('_', ' ').title()}")
            st.write(f"**Protection Score:** {best_strategy[1]['protection_score']:.1f}/100")
            st.write(f"**Avg Loss:** {best_strategy[1]['avg_loss_per_failure']:.1f} batches per failure")
            st.write(f"**Total Lost:** {best_strategy[1]['progress_lost']} batches")
            
        with col2:
            st.error(f"**❌ Worst Performer**: {worst_strategy[0].replace('_', ' ').title()}")
            st.write(f"**Protection Score:** {worst_strategy[1]['protection_score']:.1f}/100")
            st.write(f"**Avg Loss:** {worst_strategy[1]['avg_loss_per_failure']:.1f} batches per failure")
            st.write(f"**Total Lost:** {worst_strategy[1]['progress_lost']} batches")
        
        # Detailed analysis
        st.subheader("Detailed Strategy Comparison")
        
        for strategy, perf in strategy_performance.items():
            strategy_name = strategy.replace('_', ' ').title()
            
            with st.expander(f"{strategy_name} Analysis"):
                col1, col2 = st.columns(2)
                
                with col1:
                    st.metric("Protection Score", f"{perf['protection_score']:.1f}/100")
                    st.metric("Total Progress Lost", f"{perf['progress_lost']} batches")
                    st.metric("Checkpoints Created", perf['checkpoints'])
                    
                with col2:
                    st.metric("Average Loss per Failure", f"{perf['avg_loss_per_failure']:.1f} batches")
                    st.metric("Failures Experienced", perf['failures'])
                    st.metric("Training Time", f"{perf['training_time']:.1f}s")
                
                # Recommendation based on performance
                if perf['protection_score'] >= 80:
                    st.success("**Recommendation:** Excellent protection - use for critical workloads")
                elif perf['protection_score'] >= 60:
                    st.info("**Recommendation:** Good balance - suitable for most applications")
                else:
                    st.warning("**Recommendation:** Poor protection - consider parameter tuning")

    def _render_export_options(self):
        """Render export options for results"""
        col1, col2 = st.columns(2)
        
        with col1:
            # JSON download
            json_str = json.dumps(self.results, indent=2)
            st.download_button(
                label="Download JSON Results",
                data=json_str,
                file_name=f"checkpoint_results_{datetime.now().strftime('%Y%m%d_%H%M')}.json",
                mime="application/json",
                use_container_width=True
            )
        
        with col2:
            # Show raw JSON
            with st.expander("View Raw Results"):
                st.json(self.results)

    def main(self):
        """Main application flow"""
        # Header
        st.markdown('<h1 class="main-header">Checkpoint Strategy Analysis Dashboard</h1>', 
                   unsafe_allow_html=True)
        
        # Info box
        st.markdown("""
        <div class="info-box">
        <h4>About this Dashboard</h4>
        <p>This tool analyzes different checkpointing strategies for fault-tolerant machine learning training. 
        Compare time-based, progress-based, and milestone-based strategies to find the optimal approach for your workload.</p>
        </div>
        """, unsafe_allow_html=True)
        
        # Sidebar configuration
        experiment_config = self.render_sidebar()
        
        if experiment_config:
            # Use the clean execution dashboard
            self.render_execution_dashboard(experiment_config)
        else:
            # Show instructions when no experiment is running
            st.info("""
            ### Getting Started
            
            1. Configure your experiment in the sidebar
            2. Select dataset and adjust strategy parameters  
            3. Click 'Start Experiment' to begin analysis
            4. View comprehensive results and analysis
            
            The dashboard runs your actual training code and provides detailed analysis of each checkpointing strategy's performance.
            """)

# Run the application
if __name__ == "__main__":
    dashboard = CheckpointDashboard()
    dashboard.main()