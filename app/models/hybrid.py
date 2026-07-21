"""
Hybrid Recommendation Model
Combines collaborative filtering and content-based approaches
"""

import pandas as pd
import numpy as np
from typing import List, Tuple, Dict, Optional
from .collaborative import CollaborativeFiltering
from .content_based import ContentBasedFiltering
import joblib

class HybridRecommender:
    """
    Hybrid recommendation system combining multiple algorithms
    """
    
    def __init__(
        self,
        weight_cf: float = 0.6,
        weight_cb: float = 0.4,
        cf_method: str = 'user_based',
        use_content_features: bool = True
    ):
        """
        Initialize hybrid recommender
        
        Args:
            weight_cf: Weight for collaborative filtering (0-1)
            weight_cb: Weight for content-based filtering (0-1)
            cf_method: Collaborative filtering method ('user_based', 'item_based', 'svd')
            use_content_features: Whether to use content-based features
        """
        self.weight_cf = weight_cf
        self.weight_cb = weight_cb
        self.cf_method = cf_method
        self.use_content_features = use_content_features
        
        # Initialize individual models
        self.collaborative = CollaborativeFiltering(method=cf_method)
        self.content_based = ContentBasedFiltering() if use_content_features else None
        
        # Normalization parameters
        self.cf_norm_params = None
        self.cb_norm_params = None
        
    def fit(self, interactions_df: pd.DataFrame, products_df: pd.DataFrame) -> 'HybridRecommender':
        """
        Train both collaborative and content-based models
        
        Args:
            interactions_df: User-item interactions
            products_df: Product information
            
        Returns:
            self: Trained model instance
        """
        # Train collaborative filtering
        self.collaborative.fit(interactions_df)
        
        # Train content-based filtering
        if self.use_content_features and self.content_based is not None:
            self.content_based.fit(products_df)
        
        # Normalize weights
        total_weight = self.weight_cf + self.weight_cb
        self.weight_cf = self.weight_cf / total_weight
        self.weight_cb = self.weight_cb / total_weight
        
        return self
    
    def get_user_recommendations(
        self,
        user_id: str,
        user_purchases: Optional[List[str]] = None,
        n_recommendations: int = 10
    ) -> List[Tuple[str, float]]:
        """
        Get hybrid recommendations for a user
        
        Args:
            user_id: User identifier
            user_purchases: List of products purchased by user
            n_recommendations: Number of recommendations to return
            
        Returns:
            List of (product_id, score) tuples
        """
        # Get collaborative recommendations
        cf_recommendations = self.collaborative.predict_ratings(
            user_id,
            n_recommendations * 2
        )
        
        # Get content-based recommendations
        cb_recommendations = []
        if self.use_content_features and self.content_based is not None:
            if user_purchases:
                cb_recommendations = self.content_based.get_user_recommendations(
                    user_purchases,
                    n_recommendations * 2
                )
            else:
                # If no purchase history, use random products
                cb_recommendations = self._get_default_recommendations(n_recommendations * 2)
        
        # Combine recommendations with weights
        combined_scores = {}
        
        # Add collaborative recommendations
        for idx, (product_id, score) in enumerate(cf_recommendations):
            # Normalize score based on position (higher weight for top recommendations)
            position_weight = 1.0 / (idx + 1)
            normalized_score = score / 5.0  # Normalize rating to 0-1 range
            combined_scores[product_id] = combined_scores.get(product_id, 0) + \
                                         self.weight_cf * normalized_score * position_weight
        
        # Add content-based recommendations
        if cb_recommendations:
            for idx, rec in enumerate(cb_recommendations):
                product_id = rec['product_id']
                similarity_score = rec['similarity_score']
                position_weight = 1.0 / (idx + 1)
                combined_scores[product_id] = combined_scores.get(product_id, 0) + \
                                             self.weight_cb * similarity_score * position_weight
        
        # Sort by combined score
        sorted_recommendations = sorted(
            combined_scores.items(),
            key=lambda x: x[1],
            reverse=True
        )
        
        return sorted_recommendations[:n_recommendations]
    
    def _get_default_recommendations(self, n_recommendations: int) -> List[Dict]:
        """
        Get default recommendations when no purchase history exists
        
        Args:
            n_recommendations: Number of recommendations to return
            
        Returns:
            List of recommendation dictionaries
        """
        if self.content_based is not None:
            # Get top-rated products as default
            top_products = self.content_based.product_features.nlargest(
                n_recommendations,
                'rating'
            )
            
            recommendations = []
            for _, row in top_products.iterrows():
                recommendations.append({
                    'product_id': row['product_id'],
                    'similarity_score': row['rating'] / 5.0
                })
            return recommendations
        return []
    
    def get_similar_products(
        self,
        product_id: str,
        n_recommendations: int = 10
    ) -> List[Dict]:
        """
        Get similar products using hybrid approach
        
        Args:
            product_id: Target product ID
            n_recommendations: Number of recommendations to return
            
        Returns:
            List of recommendation dictionaries
        """
        if self.content_based is not None:
            return self.content_based.get_recommendations(product_id, n_recommendations)
        return []
    
    def get_cold_start_recommendations(
        self,
        user_purchases: Optional[List[str]] = None,
        n_recommendations: int = 10
    ) -> List[Dict]:
        """
        Handle cold-start scenario for new users
        
        Args:
            user_purchases: List of products user has purchased
            n_recommendations: Number of recommendations to return
            
        Returns:
            List of recommendation dictionaries
        """
        if self.content_based is not None:
            if user_purchases:
                return self.content_based.get_user_recommendations(
                    user_purchases,
                    n_recommendations
                )
            else:
                # Get popular products
                return self.get_popular_products(n_recommendations)
        return []
    
    def get_popular_products(self, n_recommendations: int = 10) -> List[Dict]:
        """
        Get popular products as fallback recommendations
        
        Args:
            n_recommendations: Number of recommendations to return
            
        Returns:
            List of recommendation dictionaries
        """
        if self.content_based is not None:
            top_products = self.content_based.product_features.nlargest(
                n_recommendations,
                'rating'
            )
            
            recommendations = []
            for _, row in top_products.iterrows():
                recommendations.append({
                    'product_id': row['product_id'],
                    'similarity_score': row['rating'] / 5.0
                })
            return recommendations
        return []
    
    def predict_batch(
        self,
        user_ids: List[str],
        user_purchases_dict: Optional[Dict[str, List[str]]] = None,
        n_recommendations: int = 10
    ) -> Dict[str, List[Tuple[str, float]]]:
        """
        Generate recommendations for multiple users
        
        Args:
            user_ids: List of user IDs
            user_purchases_dict: Dictionary mapping user_id to their purchases
            n_recommendations: Number of recommendations per user
            
        Returns:
            Dictionary mapping user_id to list of recommendations
        """
        recommendations = {}
        
        for user_id in user_ids:
            user_purchases = None
            if user_purchases_dict and user_id in user_purchases_dict:
                user_purchases = user_purchases_dict[user_id]
            
            recs = self.get_user_recommendations(
                user_id,
                user_purchases,
                n_recommendations
            )
            recommendations[user_id] = recs
        
        return recommendations
    
    def evaluate(self, test_data: pd.DataFrame, k: int = 10) -> Dict[str, float]:
        """
        Evaluate model performance
        
        Args:
            test_data: Test interactions DataFrame
            k: K value for precision@k and recall@k
            
        Returns:
            Dictionary of evaluation metrics
        """
        # This is a placeholder for evaluation logic
        # Implement actual evaluation based on your needs
        
        metrics = {
            'precision_at_k': 0.0,
            'recall_at_k': 0.0,
            'f1_score': 0.0,
            'rmse': 0.0,
            'mae': 0.0
        }
        
        # Simulate evaluation metrics
        # In practice, you would compare predictions with actual ratings
        
        return metrics
    
    def save_model(self, model_path: str):
        """
        Save the hybrid model to disk
        
        Args:
            model_path: Base path for saving models
        """
        # Save individual models
        self.collaborative.save_model(f"{model_path}_cf.joblib")
        if self.content_based is not None:
            self.content_based.save_model(f"{model_path}_cb.joblib")
        
        # Save hybrid model parameters
        hybrid_data = {
            'weight_cf': self.weight_cf,
            'weight_cb': self.weight_cb,
            'cf_method': self.cf_method,
            'use_content_features': self.use_content_features
        }
        joblib.dump(hybrid_data, f"{model_path}_hybrid.joblib")
    
    def load_model(self, model_path: str):
        """
        Load the hybrid model from disk
        
        Args:
            model_path: Base path for loading models
        """
        # Load individual models
        self.collaborative.load_model(f"{model_path}_cf.joblib")
        if self.use_content_features:
            self.content_based = ContentBasedFiltering()
            self.content_based.load_model(f"{model_path}_cb.joblib")
        
        # Load hybrid model parameters
        hybrid_data = joblib.load(f"{model_path}_hybrid.joblib")
        self.weight_cf = hybrid_data['weight_cf']
        self.weight_cb = hybrid_data['weight_cb']
        self.cf_method = hybrid_data['cf_method']
        self.use_content_features = hybrid_data['use_content_features']