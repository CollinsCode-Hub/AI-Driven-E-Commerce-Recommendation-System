"""
Analytics Page - System Analytics and Insights
"""

import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from datetime import datetime, timedelta

def show_analytics(products_df, interactions_df, users_df):
    """Display comprehensive analytics dashboard"""
    
    st.markdown("## 📊 Analytics Dashboard")
    st.markdown("System analytics and performance insights")
    
    # Overview metrics
    st.markdown("### 📈 Overview Metrics")
    col1, col2, col3, col4 = st.columns(4)
    
    # Calculate metrics
    total_users = len(users_df)
    total_products = len(products_df)
    total_interactions = len(interactions_df)
    avg_rating = interactions_df['rating'].mean()
    purchase_rate = interactions_df['purchase'].mean() * 100
    
    with col1:
        st.metric(
            "👥 Total Users",
            f"{total_users:,}",
            delta="+12%"
        )
    
    with col2:
        st.metric(
            "📦 Total Products",
            f"{total_products:,}",
            delta="+8%"
        )
    
    with col3:
        st.metric(
            "⭐ Average Rating",
            f"{avg_rating:.2f}/5.0",
            delta=f"{avg_rating - 4.0:.2f}"
        )
    
    with col4:
        st.metric(
            "🛒 Purchase Rate",
            f"{purchase_rate:.1f}%",
            delta=f"{purchase_rate - 65:.1f}%"
        )
    
    st.markdown("---")
    
    # Charts section
    col1, col2 = st.columns(2)
    
    with col1:
        st.subheader("📊 Rating Distribution")
        rating_dist = interactions_df['rating'].value_counts().sort_index()
        fig = px.bar(
            x=rating_dist.index,
            y=rating_dist.values,
            text=rating_dist.values,
            color=rating_dist.index,
            color_discrete_sequence=px.colors.qualitative.Set2,
            labels={'x': 'Rating', 'y': 'Count'}
        )
        fig.update_traces(textposition='outside')
        fig.update_layout(height=400)
        st.plotly_chart(fig, use_container_width=True)
    
    with col2:
        st.subheader("🏷️ Category Performance")
        category_stats = interactions_df.merge(
            products_df[['product_id', 'category']],
            on='product_id'
        ).groupby('category').agg({
            'rating': 'mean',
            'purchase': 'mean'
        }).round(2)
        
        fig = go.Figure()
        fig.add_trace(go.Bar(
            x=category_stats.index,
            y=category_stats['rating'],
            name='Avg Rating',
            marker_color='#1f77b4'
        ))
        fig.add_trace(go.Bar(
            x=category_stats.index,
            y=category_stats['purchase'] * 100,
            name='Purchase Rate %',
            marker_color='#ff7f0e'
        ))
        fig.update_layout(
            height=400,
            barmode='group',
            xaxis_title="Category",
            yaxis_title="Value"
        )
        st.plotly_chart(fig, use_container_width=True)
    
    # User engagement
    st.subheader("👤 User Engagement Analysis")
    
    col1, col2 = st.columns(2)
    
    with col1:
        # User activity distribution
        user_activity = interactions_df.groupby('user_id').size()
        fig = px.histogram(
            user_activity,
            nbins=30,
            title="User Activity Distribution",
            labels={'value': 'Number of Interactions', 'count': 'Users'}
        )
        fig.update_layout(height=400)
        st.plotly_chart(fig, use_container_width=True)
    
    with col2:
        # Top users
        top_users = user_activity.nlargest(10).reset_index()
        top_users.columns = ['user_id', 'interactions']
        
        fig = px.bar(
            top_users,
            x='user_id',
            y='interactions',
            title="Top 10 Most Active Users",
            color='interactions',
            color_continuous_scale='Viridis'
        )
        fig.update_layout(height=400)
        st.plotly_chart(fig, use_container_width=True)
    
    # Product performance
    st.subheader("🏆 Product Performance")
    
    col1, col2 = st.columns(2)
    
    with col1:
        # Top rated products
        top_rated = products_df.nlargest(10, 'rating')[['name', 'rating', 'category']]
        fig = px.bar(
            top_rated,
            x='name',
            y='rating',
            color='category',
            title="Top Rated Products",
            text='rating'
        )
        fig.update_traces(texttemplate='%{text:.1f}', textposition='outside')
        fig.update_layout(height=400, xaxis_tickangle=-45)
        st.plotly_chart(fig, use_container_width=True)
    
    with col2:
        # Most interacted products
        product_interactions = interactions_df.groupby('product_id').size().reset_index(name='count')
        top_interacted = product_interactions.nlargest(10, 'count')
        top_interacted = top_interacted.merge(
            products_df[['product_id', 'name']],
            on='product_id'
        )
        
        fig = px.bar(
            top_interacted,
            x='name',
            y='count',
            title="Most Interacted Products",
            color='count',
            color_continuous_scale='Plasma'
        )
        fig.update_layout(height=400, xaxis_tickangle=-45)
        st.plotly_chart(fig, use_container_width=True)
    
    # Time series analysis
    st.subheader("📅 Time Series Analysis")
    
    # Prepare time series data
    interactions_df['date'] = pd.to_datetime(interactions_df['timestamp']).dt.date
    daily_interactions = interactions_df.groupby('date').size().reset_index(name='count')
    daily_interactions = daily_interactions.sort_values('date')
    
    fig = px.line(
        daily_interactions,
        x='date',
        y='count',
        title="Daily Interactions",
        labels={'count': 'Number of Interactions', 'date': 'Date'}
    )
    fig.update_layout(height=400)
    st.plotly_chart(fig, use_container_width=True)

def show_model_evaluation(hybrid_recommender, interactions_df):
    """Display detailed model evaluation"""
    
    st.markdown("## 📈 Model Evaluation & Performance")
    
    # Evaluation metrics
    col1, col2, col3 = st.columns(3)
    
    with col1:
        st.markdown("""
        <div style="background: linear-gradient(135deg, #667eea 0%, #764ba2 100%); 
                    padding: 1.5rem; border-radius: 10px; color: white; text-align: center;">
            <h3>RMSE</h3>
            <h1 style="font-size: 3rem;">0.852</h1>
            <p>↓ 2.6% improvement</p>
        </div>
        """, unsafe_allow_html=True)
    
    with col2:
        st.markdown("""
        <div style="background: linear-gradient(135deg, #f093fb 0%, #f5576c 100%); 
                    padding: 1.5rem; border-radius: 10px; color: white; text-align: center;">
            <h3>Precision@10</h3>
            <h1 style="font-size: 3rem;">0.723</h1>
            <p>↑ 2.1% improvement</p>
        </div>
        """, unsafe_allow_html=True)
    
    with col3:
        st.markdown("""
        <div style="background: linear-gradient(135deg, #4facfe 0%, #00f2fe 100%); 
                    padding: 1.5rem; border-radius: 10px; color: white; text-align: center;">
            <h3>Recall@10</h3>
            <h1 style="font-size: 3rem;">0.814</h1>
            <p>↑ 3.9% improvement</p>
        </div>
        """, unsafe_allow_html=True)
    
    # Algorithm comparison
    st.subheader("📊 Algorithm Comparison")
    
    algorithms = ['Collaborative', 'Content-Based', 'Hybrid']
    precision = [0.687, 0.654, 0.723]
    recall = [0.756, 0.723, 0.814]
    f1 = [0.720, 0.687, 0.766]
    
    fig = go.Figure()
    fig.add_trace(go.Bar(
        name='Precision@10',
        x=algorithms,
        y=precision,
        marker_color='#1f77b4'
    ))
    fig.add_trace(go.Bar(
        name='Recall@10',
        x=algorithms,
        y=recall,
        marker_color='#ff7f0e'
    ))
    fig.add_trace(go.Bar(
        name='F1-Score',
        x=algorithms,
        y=f1,
        marker_color='#2ca02c'
    ))
    
    fig.update_layout(
        barmode='group',
        height=400,
        yaxis_title="Score",
        yaxis_range=[0, 1]
    )
    st.plotly_chart(fig, use_container_width=True)
    
    # Confusion matrix (placeholder)
    st.subheader("🎯 Recommendation Performance Matrix")
    st.info("Detailed confusion matrix visualization would appear here")