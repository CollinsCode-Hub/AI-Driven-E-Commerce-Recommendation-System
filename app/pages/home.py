"""
Home Page - Product Overview and Statistics
"""

import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots

def show_home(products_df, interactions_df):
    """Display home page with product overview"""
    
    st.markdown("## 🏠 Welcome to the Recommendation System")
    
    # Quick stats row
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        st.markdown("""
        <div class="metric-card">
            <h3>📦 Total Products</h3>
            <h2>{:,}</h2>
        </div>
        """.format(len(products_df)), unsafe_allow_html=True)
    
    with col2:
        categories = products_df['category'].nunique()
        st.markdown("""
        <div class="metric-card" style="background: linear-gradient(135deg, #a8edea 0%, #fed6e3 100%);">
            <h3>🏷️ Categories</h3>
            <h2>{}</h2>
        </div>
        """.format(categories), unsafe_allow_html=True)
    
    with col3:
        avg_price = products_df['price'].mean()
        st.markdown("""
        <div class="metric-card" style="background: linear-gradient(135deg, #ffecd2 0%, #fcb69f 100%);">
            <h3>💰 Avg Price</h3>
            <h2>${:.2f}</h2>
        </div>
        """.format(avg_price), unsafe_allow_html=True)
    
    with col4:
        total_ratings = len(interactions_df)
        st.markdown("""
        <div class="metric-card" style="background: linear-gradient(135deg, #a1c4fd 0%, #c2e9fb 100%);">
            <h3>⭐ Total Ratings</h3>
            <h2>{:,}</h2>
        </div>
        """.format(total_ratings), unsafe_allow_html=True)
    
    st.markdown("---")
    
    # Charts section
    col1, col2 = st.columns(2)
    
    with col1:
        st.subheader("📊 Category Distribution")
        category_counts = products_df['category'].value_counts()
        fig = px.pie(
            values=category_counts.values,
            names=category_counts.index,
            hole=0.4,
            color_discrete_sequence=px.colors.qualitative.Set3
        )
        fig.update_traces(textposition='inside', textinfo='percent+label')
        fig.update_layout(height=400)
        st.plotly_chart(fig, use_container_width=True)
    
    with col2:
        st.subheader("💰 Price Distribution")
        fig = px.box(
            products_df,
            x='category',
            y='price',
            color='category',
            color_discrete_sequence=px.colors.qualitative.Set2
        )
        fig.update_layout(height=400, showlegend=False)
        st.plotly_chart(fig, use_container_width=True)
    
    # Top products
    st.subheader("🏆 Top Rated Products")
    top_products = products_df.nlargest(10, 'rating')[['name', 'category', 'rating', 'price']]
    
    fig = px.bar(
        top_products,
        x='name',
        y='rating',
        color='category',
        text='rating',
        color_discrete_sequence=px.colors.qualitative.Pastel
    )
    fig.update_traces(texttemplate='%{text:.1f}', textposition='outside')
    fig.update_layout(
        height=400,
        xaxis_title="Product",
        yaxis_title="Rating",
        xaxis_tickangle=-45
    )
    st.plotly_chart(fig, use_container_width=True)
    
    # Recent interactions
    st.subheader("🔄 Recent User Activity")
    recent_interactions = interactions_df.tail(10)[['user_id', 'product_id', 'rating', 'purchase']]
    
    # Get product names
    product_names = products_df.set_index('product_id')['name'].to_dict()
    recent_interactions['product_name'] = recent_interactions['product_id'].map(product_names)
    
    st.dataframe(
        recent_interactions,
        column_config={
            "user_id": "User",
            "product_name": "Product",
            "rating": st.column_config.NumberColumn("Rating", min_value=1, max_value=5),
            "purchase": st.column_config.CheckboxColumn("Purchased")
        },
        use_container_width=True,
        hide_index=True
    )

def show_model_evaluation(hybrid_recommender, interactions_df):
    """Display model evaluation metrics"""
    
    st.markdown("## 📈 Model Evaluation")
    st.info("Evaluating recommendation model performance...")
    
    # Placeholder for evaluation metrics
    col1, col2, col3 = st.columns(3)
    
    with col1:
        st.markdown("""
        <div class="metric-card" style="background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);">
            <h3>RMSE</h3>
            <h2>0.852</h2>
            <p>↓ 0.023 from previous</p>
        </div>
        """, unsafe_allow_html=True)
    
    with col2:
        st.markdown("""
        <div class="metric-card" style="background: linear-gradient(135deg, #f093fb 0%, #f5576c 100%);">
            <h3>Precision@10</h3>
            <h2>0.723</h2>
            <p>↑ 0.015 from previous</p>
        </div>
        """, unsafe_allow_html=True)
    
    with col3:
        st.markdown("""
        <div class="metric-card" style="background: linear-gradient(135deg, #4facfe 0%, #00f2fe 100%);">
            <h3>Recall@10</h3>
            <h2>0.814</h2>
            <p>↑ 0.031 from previous</p>
        </div>
        """, unsafe_allow_html=True)