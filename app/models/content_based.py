"""
Content-Based Filtering Recommendation Model
Uses product features to recommend similar products
"""

import pandas as pd
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.preprocessing import MinMaxScaler
import joblib
from typing import List, Dict, Optional
import warnings
warnings.filterwarnings('ignore')

class ContentBasedFiltering:
    """
    Content-based recommendation system using product features and TF-IDF
    """
    
    def __init__(self, use_tfidf: bool = True, use_categories: bool = True):
        """
        Initialize content-based filtering model
        
        Args:
            use_tfidf: Whether to use TF-IDF for text features
            use_categories: Whether to use category information
        """
        self.use_tfidf = use_tfidf
        self.use_categories = use_categories
        self.tfidf_vectorizer = None
        self.tfidf_matrix = None
        self.feature_names = None
        self.product_features = None
        self.product_ids = None
        self.product_index_map = {}
        self.scaler = MinMaxScaler()
        
    def fit(self, products_df: pd.DataFrame) -> 'ContentBasedFiltering':
        """
        Train the content-based model using product features
        
        Args:
            products_df: DataFrame with product information
            
        Returns:
            self: Trained model instance
        """
        self.product_features = products_df.copy()
        self.product_ids = products_df['product_id'].tolist()
        self.product_index_map = {pid: idx for idx, pid in enumerate(self.product_ids)}
        
        # Prepare features
        features = []
        
        # Add text features (name, description)
        if self.use_tfidf:
            # Combine text features
            text_features = products_df['name'].fillna('')
            if 'description' in products_df.columns:
                text_features += ' ' + products_df['description'].fillna('')
            
            # Apply TF-IDF
            self.tfidf_vectorizer = TfidfVectorizer(
                stop_words='english',
                max_features=500,
                ngram_range=(1, 2)
            )
            tfidf_matrix = self.tfidf_vectorizer.fit_transform(text_features)
            features.append(tfidf_matrix.toarray())
        
        # Add categorical features
        if self.use_categories:
            # One-hot encode categories
            if 'category' in products_df.columns:
                category_dummies = pd.get_dummies(products_df['category'], prefix='cat')
                features.append(category_dummies.values)
            
            # One-hot encode brand
            if 'brand' in products_df.columns:
                brand_dummies = pd.get_dummies(products_df['brand'], prefix='brand')
                features.append(brand_dummies.values)
        
        # Add numerical features (normalized)
        numerical_features = []
        if 'price' in products_df.columns:
            price_normalized = self.scaler.fit_transform(
                products_df[['price']].values
            )
            numerical_features.append(price_normalized)
        
        if 'rating' in products_df.columns:
            rating_normalized = self.scaler.fit_transform(
                products_df[['rating']].values
            )
            numerical_features.append(rating_normalized)
        
        if numerical_features:
            features.append(np.concatenate(numerical_features, axis=1))
        
        # Combine all features
        if features:
            self.feature_matrix = np.concatenate(features, axis=1)
        else:
            raise ValueError("No features available for content-based filtering")
        
        # Compute similarity matrix
        self.similarity_matrix = cosine_similarity(self.feature_matrix)
        
        return self
    
    def get_recommendations(self, product_id: str, n_recommendations: int = 10) -> List[Dict]:
        """
        Get content-based recommendations for a product
        
        Args:
            product_id: Target product ID
            n_recommendations: Number of recommendations to return
            
        Returns:
            List of recommendation dictionaries with product_id and similarity_score
        """
        if product_id not in self.product_index_map:
            return []
        
        product_idx = self.product_index_map[product_id]
        similarities = self.similarity_matrix[product_idx]
        
        # Get similar products (excluding self)
        similar_indices = similarities.argsort()[::-1][1:n_recommendations+1]
        
        recommendations = []
        for idx in similar_indices:
            recommendations.append({
                'product_id': self.product_ids[idx],
                'similarity_score': similarities[idx]
            })
        
        return recommendations
    
    def get_user_recommendations(self, user_purchases: List[str], n_recommendations: int = 10) -> List[Dict]:
        """
        Get recommendations based on user's purchase history
        
        Args:
            user_purchases: List of product IDs purchased by the user
            n_recommendations: Number of recommendations to return
            
        Returns:
            List of recommendation dictionaries
        """
        if not user_purchases:
            return []
        
        # Filter products that user has purchased
        valid_purchases = [pid for pid in user_purchases if pid in self.product_index_map]
        if not valid_purchases:
            return []
        
        # Create user profile vector (average of purchased product features)
        user_profile = np.zeros(self.feature_matrix.shape[1])
        count = 0
        
        for product_id in valid_purchases:
            idx = self.product_index_map[product_id]
            user_profile += self.feature_matrix[idx]
            count += 1
        
        user_profile = user_profile / count
        user_profile = user_profile.reshape(1, -1)
        
        # Compute similarity with all products
        similarities = cosine_similarity(user_profile, self.feature_matrix).flatten()
        
        # Get top similar products (excluding purchased ones)
        purchased_indices = [self.product_index_map[pid] for pid in valid_purchases]
        similar_indices = similarities.argsort()[::-1]
        
        recommendations = []
        for idx in similar_indices:
            if idx not in purchased_indices:
                recommendations.append({
                    'product_id': self.product_ids[idx],
                    'similarity_score': similarities[idx]
                })
                if len(recommendations) >= n_recommendations:
                    break
        
        return recommendations
    
    def get_similar_products_by_category(self, product_id: str, n_recommendations: int = 10) -> List[Dict]:
        """
        Get similar products within the same category
        
        Args:
            product_id: Target product ID
            n_recommendations: Number of recommendations to return
            
        Returns:
            List of recommendation dictionaries
        """
        if product_id not in self.product_index_map:
            return []
        
        # Get product category
        product_category = self.product_features[
            self.product_features['product_id'] == product_id
        ]['category'].iloc[0]
        
        # Get all products in same category
        same_category = self.product_features[
            self.product_features['category'] == product_category
        ]['product_id'].tolist()
        
        # Remove the target product
        same_category = [pid for pid in same_category if pid != product_id]
        
        if not same_category:
            return []
        
        # Get recommendations
        all_recommendations = self.get_recommendations(product_id, n_recommendations * 2)
        
        # Filter recommendations to same category
        category_recommendations = [
            rec for rec in all_recommendations 
            if rec['product_id'] in same_category
        ]
        
        return category_recommendations[:n_recommendations]
    
    def save_model(self, model_path: str):
        """
        Save the model to disk
        
        Args:
            model_path: Path where model should be saved
        """
        model_data = {
            'tfidf_vectorizer': self.tfidf_vectorizer,
            'feature_matrix': self.feature_matrix,
            'similarity_matrix': self.similarity_matrix,
            'product_ids': self.product_ids,
            'product_index_map': self.product_index_map,
            'product_features': self.product_features,
            'scaler': self.scaler,
            'use_tfidf': self.use_tfidf,
            'use_categories': self.use_categories
        }
        joblib.dump(model_data, model_path)
    
    def load_model(self, model_path: str):
        """
        Load the model from disk
        
        Args:
            model_path: Path to saved model
        """
        model_data = joblib.load(model_path)
        self.tfidf_vectorizer = model_data['tfidf_vectorizer']
        self.feature_matrix = model_data['feature_matrix']
        self.similarity_matrix = model_data['similarity_matrix']
        self.product_ids = model_data['product_ids']
        self.product_index_map = model_data['product_index_map']
        self.product_features = model_data['product_features']
        self.scaler = model_data['scaler']
        self.use_tfidf = model_data['use_tfidf']
        self.use_categories = model_data['use_categories']
    
    def get_feature_importance(self) -> Dict[str, float]:
        """
        Get feature importance scores (if using TF-IDF)
        
        Returns:
            Dictionary of feature importance scores
        """
        if self.tfidf_vectorizer is not None:
            feature_names = self.tfidf_vectorizer.get_feature_names_out()
            # Calculate average importance across all products
            avg_importance = np.mean(self.feature_matrix[:, :len(feature_names)], axis=0)
            importance_dict = dict(zip(feature_names, avg_importance))
            return dict(sorted(importance_dict.items(), key=lambda x: x[1], reverse=True)[:20])
        return {}