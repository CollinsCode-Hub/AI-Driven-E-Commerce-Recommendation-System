"""
Recommendations Page - Get Personalized Product Recommendations
"""

import streamlit as st
import pandas as pd
import plotly.express as px

def show_recommendations(hybrid_recommender, users_df, products_df, interactions_df):
    """Display personalized recommendations for users"""
    
    st.markdown("## 🎯 Personalized Recommendations")
    st.markdown("Get AI-powered product recommendations based on user preferences")
    
    # User selection
    col1, col2 = st.columns([1, 2])
    
    with col1:
        st.markdown("### 👤 Select User")
        user_ids = users_df['user_id'].tolist()
        selected_user = st.selectbox(
            "Choose a user",
            user_ids,
            index=0,
            key="user_select"
        )
        
        # Get user details
        user_data = users_df[users_df['user_id'] == selected_user].iloc[0]
        
        st.markdown("### 📋 User Profile")
        st.info(f"""
        **ID:** {user_data['user_id']}
        **Age:** {user_data['age']}
        **Gender:** {user_data['gender']}
        **Location:** {user_data['location']}
        **Member Since:** {pd.to_datetime(user_data['signup_date']).strftime('%Y-%m-%d')}
        """)
        
        # User purchase history
        user_purchases = interactions_df[
            (interactions_df['user_id'] == selected_user) & 
            (interactions_df['purchase'] == 1)
        ]
        
        st.markdown(f"### 🛒 Purchase History")
        st.markdown(f"**Total Purchases:** {len(user_purchases)}")
        
        if len(user_purchases) > 0:
            # Get product names
            product_names = products_df.set_index('product_id')['name'].to_dict()
            purchased_products = user_purchases['product_id'].map(product_names).tolist()
            
            for product in purchased_products[:5]:
                st.markdown(f"- {product}")
            
            if len(purchased_products) > 5:
                st.markdown(f"... and {len(purchased_products) - 5} more")
    
    with col2:
        st.markdown("### 🤖 AI Recommendations")
        
        # Get recommendations button
        if st.button("🎯 Get Recommendations", type="primary", use_container_width=True):
            with st.spinner("Generating personalized recommendations..."):
                # Get user's purchased products
                user_purchases = interactions_df[
                    (interactions_df['user_id'] == selected_user) & 
                    (interactions_df['purchase'] == 1)
                ]['product_id'].tolist()
                
                # Get recommendations
                recommendations = hybrid_recommender.get_user_recommendations(
                    selected_user,
                    user_purchases,
                    n_recommendations=12
                )
            
            if recommendations:
                st.markdown("#### 🌟 Top Recommendations")
                
                # Display recommendations in grid
                cols = st.columns(3)
                for idx, (product_id, score) in enumerate(recommendations):
                    # Get product details
                    product = products_df[products_df['product_id'] == product_id].iloc[0]
                    
                    with cols[idx % 3]:
                        st.markdown(f"""
                        <div class="recommendation-card">
                            <h4>{product['name']}</h4>
                            <p><strong>Category:</strong> {product['category']}</p>
                            <p><strong>Brand:</strong> {product['brand']}</p>
                            <p><strong>Price:</strong> 💰 ${product['price']:.2f}</p>
                            <p><strong>Rating:</strong> ⭐ {product['rating']:.1f}/5.0</p>
                            <p><strong>Match Score:</strong> {score:.2%}</p>
                            <p><small>Stock: {product['stock']} units</small></p>
                        </div>
                        """, unsafe_allow_html=True)
                
                # Recommendation statistics
                st.markdown("---")
                st.markdown("#### 📊 Recommendation Insights")
                
                # Get category distribution of recommendations
                rec_products = [pid for pid, _ in recommendations]
                rec_categories = products_df[products_df['product_id'].isin(rec_products)]['category']
                category_counts = rec_categories.value_counts()
                
                fig = px.pie(
                    values=category_counts.values,
                    names=category_counts.index,
                    title="Recommendation Category Distribution",
                    color_discrete_sequence=px.colors.qualitative.Set3
                )
                st.plotly_chart(fig, use_container_width=True)
            
            else:
                st.warning("No recommendations available for this user. Try selecting a different user.")
    
    # Additional features
    st.markdown("---")
    
    # Compare users
    with st.expander("🔍 Compare Users"):
        col1, col2 = st.columns(2)
        
        with col1:
            user1 = st.selectbox("Select User 1", user_ids, key="user1")
        
        with col2:
            user2 = st.selectbox("Select User 2", user_ids, key="user2")
        
        if st.button("Compare Users"):
            if user1 != user2:
                # Get user statistics
                user1_interactions = interactions_df[interactions_df['user_id'] == user1]
                user2_interactions = interactions_df[interactions_df['user_id'] == user2]
                
                col1, col2, col3 = st.columns(3)
                
                with col1:
                    st.metric(
                        "Ratings",
                        f"{len(user1_interactions)} vs {len(user2_interactions)}"
                    )
                with col2:
                    avg1 = user1_interactions['rating'].mean() if len(user1_interactions) > 0 else 0
                    avg2 = user2_interactions['rating'].mean() if len(user2_interactions) > 0 else 0
                    st.metric(
                        "Avg Rating",
                        f"{avg1:.2f} vs {avg2:.2f}"
                    )
                with col3:
                    purchase1 = user1_interactions['purchase'].mean() if len(user1_interactions) > 0 else 0
                    purchase2 = user2_interactions['purchase'].mean() if len(user2_interactions) > 0 else 0
                    st.metric(
                        "Purchase Rate",
                        f"{purchase1:.1%} vs {purchase2:.1%}"
                    )