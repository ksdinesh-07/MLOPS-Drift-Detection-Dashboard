import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
from sqlalchemy import create_engine
import pymysql
from datetime import datetime, timedelta
import joblib

# Page config
st.set_page_config(
    page_title="ML Model Drift Detection Dashboard",
    page_icon="",
    layout="wide"
)

# Title
st.title(" ML Model Health Monitoring Dashboard")
st.markdown("Real-time monitoring of model performance and data drift")

# Database connection using SQLAlchemy
@st.cache_resource
def init_connection():
    engine = create_engine('mysql+pymysql://admin:admin123@localhost:3306/drift_dashboard')
    return engine

engine = init_connection()

# Load reference statistics
@st.cache_data
def load_reference_stats():
    return joblib.load('models/reference_stats.pkl')

reference_stats = load_reference_stats()

# Load data functions
@st.cache_data(ttl=60)
def load_drift_data():
    query = "SELECT * FROM drift_metrics ORDER BY date DESC, feature"
    return pd.read_sql(query, engine)

@st.cache_data(ttl=60)
def load_accuracy_data():
    query = "SELECT * FROM accuracy_metrics ORDER BY date"
    return pd.read_sql(query, engine)

@st.cache_data(ttl=60)
def load_recent_predictions(limit=100):
    query = f"SELECT * FROM predictions ORDER BY timestamp DESC LIMIT {limit}"
    return pd.read_sql(query, engine)

# Load data
drift_df = load_drift_data()
accuracy_df = load_accuracy_data()
recent_df = load_recent_predictions()

# Sidebar filters
st.sidebar.header("Filters")
date_range = st.sidebar.date_input(
    "Select Date Range",
    value=(datetime.now() - timedelta(days=7), datetime.now()),
    max_value=datetime.now()
)

if len(date_range) == 2:
    start_date, end_date = date_range
else:
    start_date = datetime.now() - timedelta(days=7)
    end_date = datetime.now()

# ============================================================================
# SECTION 1: KEY METRICS
# ============================================================================
st.header(" Key Metrics at a Glance")

col1, col2, col3, col4 = st.columns(4)

with col1:
    if not accuracy_df.empty:
        current_accuracy = accuracy_df['accuracy_value'].iloc[-1]
        prev_accuracy = accuracy_df['accuracy_value'].iloc[-2] if len(accuracy_df) > 1 else current_accuracy
        delta = current_accuracy - prev_accuracy
        st.metric(
            "Current Accuracy", 
            f"{current_accuracy:.2%}",
            delta=f"{delta:+.2%}"
        )
    else:
        st.metric("Current Accuracy", "N/A")

with col2:
    if not drift_df.empty:
        recent_date = drift_df['date'].max()
        active_drifts = drift_df[
            (drift_df['date'] == recent_date) & 
            (drift_df['drift_detected'] == 1)
        ]['feature'].nunique()
        st.metric("Features with Drift", active_drifts)
    else:
        st.metric("Features with Drift", "N/A")

with col3:
    if not accuracy_df.empty:
        avg_accuracy = accuracy_df['accuracy_value'].mean()
        st.metric("Avg Accuracy (Period)", f"{avg_accuracy:.2%}")
    else:
        st.metric("Avg Accuracy (Period)", "N/A")

with col4:
    if not drift_df.empty:
        recent_date = drift_df['date'].max()
        high_severity = drift_df[
            (drift_df['date'] == recent_date) & 
            (drift_df['severity'] == 'HIGH')
        ]['feature'].nunique()
        st.metric("High Severity Drifts", high_severity)
    else:
        st.metric("High Severity Drifts", "N/A")

# ============================================================================
# SECTION 2: PERFORMANCE TRENDS
# ============================================================================
st.header(" Model Performance Over Time")

if not accuracy_df.empty:
    fig = make_subplots(specs=[[{"secondary_y": True}]])
    
    # Add accuracy trace
    fig.add_trace(
        go.Scatter(
            x=accuracy_df['date'],
            y=accuracy_df['accuracy_value'],
            name="Accuracy",
            line=dict(color='green', width=3),
            mode='lines+markers'
        ),
        secondary_y=False
    )
    
    # Add sample size as bars
    fig.add_trace(
        go.Bar(
            x=accuracy_df['date'],
            y=accuracy_df['sample_size'],
            name="Sample Size",
            opacity=0.3,
            marker_color='gray'
        ),
        secondary_y=True
    )
    
    # Add threshold line
    fig.add_hline(
        y=0.8, 
        line_dash="dash", 
        line_color="red",
        annotation_text="Alert Threshold",
        secondary_y=False
    )
    
    fig.update_layout(
        title="Accuracy Trend with Sample Volume",
        xaxis_title="Date",
        hovermode='x unified',
        height=400
    )
    
    fig.update_yaxes(title_text="Accuracy", secondary_y=False)
    fig.update_yaxes(title_text="Sample Size", secondary_y=True)
    
    st.plotly_chart(fig, use_container_width=True)
else:
    st.info("No accuracy data available - run drift detector first")

# ============================================================================
# SECTION 3: DRIFT DETECTION HEATMAP
# ============================================================================
st.header(" Feature Drift Heatmap")

if not drift_df.empty:
    # Create pivot table for heatmap
    pivot_df = drift_df.pivot_table(
        index='date',
        columns='feature',
        values='drift_detected',
        aggfunc='first'
    ).fillna(0)
    
    # Create heatmap
    fig = px.imshow(
        pivot_df.T,
        color_continuous_scale=['green', 'yellow', 'red'],
        aspect="auto",
        title="Drift Detection Over Time (Red = Drift Detected)"
    )
    
    fig.update_layout(height=400)
    st.plotly_chart(fig, use_container_width=True)
    
    # ============================================================================
    # SECTION 4: DETAILED DRIFT METRICS
    # ============================================================================
    st.header(" Detailed Drift Analysis")
    
    selected_feature = st.selectbox(
        "Select feature for detailed analysis",
        options=drift_df['feature'].unique()
    )
    
    feature_drift = drift_df[drift_df['feature'] == selected_feature].sort_values('date')
    
    col1, col2 = st.columns(2)
    
    with col1:
        # PSI score over time
        fig = px.line(
            feature_drift,
            x='date',
            y='psi_score',
            title=f"PSI Score Over Time - {selected_feature}"
        )
        fig.add_hline(y=0.1, line_dash="dash", line_color="orange", 
                     annotation_text="Warning")
        fig.add_hline(y=0.25, line_dash="dash", line_color="red", 
                     annotation_text="Alert")
        st.plotly_chart(fig, use_container_width=True)
    
    with col2:
        # KS p-value over time
        fig = px.line(
            feature_drift,
            x='date',
            y='ks_pvalue',
            title=f"KS Test P-Value - {selected_feature}"
        )
        fig.add_hline(y=0.05, line_dash="dash", line_color="red",
                     annotation_text="Significance Threshold")
        st.plotly_chart(fig, use_container_width=True)
    
    # Current status table
    if not feature_drift.empty:
        st.subheader(f"Current Status - {selected_feature}")
        latest = feature_drift.iloc[-1]
        
        status_cols = st.columns(4)
        with status_cols[0]:
            st.metric("PSI Score", f"{latest['psi_score']:.3f}")
        with status_cols[1]:
            st.metric("KS P-Value", f"{latest['ks_pvalue']:.3f}")
        with status_cols[2]:
            st.metric("Mean Drift", f"{latest['mean_drift']:.2f} σ")
        with status_cols[3]:
            severity_color = "🔴" if latest['severity'] == 'HIGH' else "🟡" if latest['severity'] == 'MEDIUM' else "🟢"
            st.metric("Severity", f"{severity_color} {latest['severity']}")
    
else:
    st.info("No drift data available - run drift detector first")

# ============================================================================
# SECTION 5: DISTRIBUTION COMPARISON
# ============================================================================
st.header(" Distribution Comparison")

col1, col2 = st.columns([1, 3])

with col1:
    compare_feature = st.selectbox(
        "Feature to analyze",
        options=['age', 'income', 'credit_score', 'account_tenure', 
                'num_transactions', 'customer_satisfaction'],
        key='dist_feature'
    )
    
    # Get current data for this feature
    if not recent_df.empty and compare_feature in recent_df.columns:
        current_data = recent_df[compare_feature].dropna()
        
        # Get reference distribution
        ref_mean = reference_stats['mean'][compare_feature]
        ref_std = reference_stats['std'][compare_feature]
        
        # Generate reference data
        np.random.seed(42)
        reference_data = np.random.normal(ref_mean, ref_std, 1000)
        
        with col2:
            # Create histogram comparison
            fig = make_subplots(rows=1, cols=2, 
                               subplot_titles=("Training Distribution", "Current Production"))
            
            fig.add_trace(
                go.Histogram(x=reference_data, nbinsx=30, name="Training",
                            marker_color='blue', opacity=0.7),
                row=1, col=1
            )
            
            fig.add_trace(
                go.Histogram(x=current_data, nbinsx=30, name="Current",
                            marker_color='red', opacity=0.7),
                row=1, col=2
            )
            
            # Add vertical lines for means
            fig.add_vline(x=ref_mean, line_dash="dash", line_color="green",
                         annotation_text=f"Train mean: {ref_mean:.0f}", row=1, col=1)
            fig.add_vline(x=current_data.mean(), line_dash="dash", line_color="orange",
                         annotation_text=f"Current mean: {current_data.mean():.0f}", row=1, col=2)
            
            fig.update_layout(height=400, showlegend=False)
            fig.update_xaxes(title_text=compare_feature)
            
            st.plotly_chart(fig, use_container_width=True)
            
            # Show statistics
            st.info(f"""
            **Distribution Statistics:**
            - Training: μ={ref_mean:.1f}, σ={ref_std:.1f}
            - Current: μ={current_data.mean():.1f}, σ={current_data.std():.1f}
            - Change: {((current_data.mean() - ref_mean) / ref_mean * 100):.1f}%
            """)
    else:
        st.info("No recent data available for comparison")

# ============================================================================
# SECTION 6: RECENT PREDICTIONS
# ============================================================================
st.header(" Recent Predictions")

if not recent_df.empty:
    # Show recent predictions table
    display_cols = ['record_id', 'age', 'income', 'credit_score', 
                   'prediction', 'prediction_proba', 'timestamp']
    display_df = recent_df[display_cols].head(10)
    
    # Format probability as percentage
    display_df['prediction_proba'] = display_df['prediction_proba'].apply(lambda x: f"{x:.2%}")
    
    st.dataframe(display_df, use_container_width=True)
    
    # Summary stats
    st.subheader("Prediction Summary")
    col1, col2, col3 = st.columns(3)
    
    with col1:
        st.metric("Total Predictions", len(recent_df))
    with col2:
        churn_count = recent_df['prediction'].sum()
        st.metric("Churn Predictions", churn_count)
    with col3:
        churn_rate = churn_count / len(recent_df)
        st.metric("Churn Rate", f"{churn_rate:.1%}")
else:
    st.info("No recent predictions available - run simulator and consumer first")

# Footer
st.markdown("---")
st.markdown(" **MLOps Drift Detection Dashboard** | Last updated: " + datetime.now().strftime("%Y-%m-%d %H:%M:%S"))
