"""
Main Streamlit Application Entry Point
"""

import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from datetime import datetime
import os
import sys
from pathlib import Path

# Add project root to path
sys.path.append(str(Path(__file__).parent.parent))

from app.models.hybrid import HybridRecommender
from app.utils.data_loader import DataLoader
from app.utils.evaluation import ModelEvaluator

# Page configuration
st.set_page_config(
    page_title="🛍️ AI Recommendation System",
    page_icon="🛍️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS
def load_css():
    st.markdown("""
        <style>
        /* Main Header */
        .main-header {
            font-size: 3rem;
            font-weight: bold;
            color: #1f77b4;
            text-align: center;
            margin-bottom: 2rem;
            padding: 1rem;
            background: linear-gradient(45deg, #f3f4f6, #e5e7eb);
            border-radius: 10px;
        }
        
        /* Cards */
        .card {
            background-color: white;
            padding: 1.5rem;
            border-radius: 10px;
            box-shadow: 0 4px 6px rgba(0,0,0,0.1);
            margin: 1rem 0;
            transition: transform 0.3s ease;
        }
        .card:hover {
            transform: translateY(-5px);
            box-shadow: 0 6px 12px rgba(0,0,0,0.15);
        }
        
        /* Recommendation Cards */
        .recommendation-card {
            background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
            color: white;
            padding: 1.5rem;
            border-radius: 10px;
            margin: 0.5rem 0;
            transition: transform 0.3s ease;
            cursor: pointer;
        }
        .recommendation-card:hover {
            transform: scale(1.02);
        }
        
        /* Metrics */
        .metric-card {
            background: linear-gradient(135deg, #f093fb 0%, #f5576c 100%);
            padding: 1rem;
            border-radius: 10px;
            text-align: center;
            color: white;
        }
        
        /* Sidebar */
        .sidebar-content {
            padding: 1rem;
        }
        
        /* Progress Bars */
        .stProgress > div > div {
            background-color: #1f77b4;
        }
        
        /* Custom Buttons */
        .stButton > button {
            background: linear-gradient(45deg, #fe6b8b 30%, #ff8e53 90%);
            color: white;
            border: none;
            padding: 0.5rem 2rem;
            border-radius: 25px;
            font-weight: bold;
            transition: all 0.3s ease;
        }
        .stButton > button:hover {
            transform: scale(1.05);
            box-shadow: 0 4px 15px rgba(0,0,0,0.2);
        }
        </style>
    """, unsafe_allow_html=True)

# Load CSS
load_css()

# Initialize session state
if 'hybrid_recommender' not in st.session_state:
    st.session_state.hybrid_recommender = None
if 'data_loaded' not in st.session_state:
    st.session_state.data_loaded = False
if 'products_df' not in st.session_state:
    st.session_state.products_df = None
if 'users_df' not in st.session_state:
    st.session_state.users_df = None
if 'interactions_df' not in st.session_state:
    st.session_state.interactions_df = None

@st.cache_resource
def load_data_and_models():
    """Load data and initialize models with caching"""
    try:
        data_loader = DataLoader()
        
        # Load data
        users = data_loader.load_users()
        products = data_loader.load_products()
        interactions = data_loader.load_interactions()
        
        # Initialize and train hybrid recommender
        hybrid_recommender = HybridRecommender(
            weight_cf=0.6,
            weight_cb=0.4
        )
        hybrid_recommender.fit(interactions, products)
        
        return hybrid_recommender, users, products, interactions
    
    except Exception as e:
        st.error(f"Error loading data: {str(e)}")
        return None, None, None, None

def main():
    """Main application entry point"""
    
    # Header
    st.markdown('<div class="main-header">🛍️ AI-Driven E-Commerce Recommendation System</div>', 
                unsafe_allow_html=True)
    
    # Load data
    with st.spinner("🔄 Loading recommendation models..."):
        hybrid_recommender, users_df, products_df, interactions_df = load_data_and_models()
        
        if hybrid_recommender is None:
            st.error("❌ Failed to load models. Please check your data files.")
            return
        
        # Store in session state
        st.session_state.hybrid_recommender = hybrid_recommender
        st.session_state.users_df = users_df
        st.session_state.products_df = products_df
        st.session_state.interactions_df = interactions_df
        st.session_state.data_loaded = True
    
    # Sidebar
    with st.sidebar:
        st.markdown("## 🎯 Navigation")
        page = st.radio(
            "Select Page",
            ["🏠 Home", "🎯 Recommendations", "📊 Analytics", "📈 Model Evaluation"],
            index=0
        )
        
        st.markdown("---")
        st.markdown("### 📊 System Stats")
        
        if st.session_state.data_loaded:
            col1, col2 = st.columns(2)
            with col1:
                st.metric("Users", f"{len(users_df):,}")
            with col2:
                st.metric("Products", f"{len(products_df):,}")
            
            col1, col2 = st.columns(2)
            with col1:
                st.metric("Interactions", f"{len(interactions_df):,}")
            with col2:
                avg_rating = interactions_df['rating'].mean()
                st.metric("Avg Rating", f"{avg_rating:.2f}")
        
        st.markdown("---")
        st.markdown("### 🚀 Quick Actions")
        if st.button("🔄 Refresh Data"):
            st.cache_resource.clear()
            st.rerun()
    
    # Page routing
    if page == "🏠 Home":
        from app.pages.home import show_home
        show_home(products_df, interactions_df)
    
    elif page == "🎯 Recommendations":
        from app.pages.recommendations import show_recommendations
        show_recommendations(
            hybrid_recommender,
            users_df,
            products_df,
            interactions_df
        )
    
    elif page == "📊 Analytics":
        from app.pages.analytics import show_analytics
        show_analytics(products_df, interactions_df, users_df)
    
    elif page == "📈 Model Evaluation":
        from app.pages.analytics import show_model_evaluation
        show_model_evaluation(hybrid_recommender, interactions_df)

if __name__ == "__main__":
    main()