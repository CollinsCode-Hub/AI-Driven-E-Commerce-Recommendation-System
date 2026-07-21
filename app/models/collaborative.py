"""
Collaborative Filtering Recommendation Model
Implements user-based and item-based collaborative filtering
"""

import pandas as pd
import numpy as np
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.decomposition import TruncatedSVD
from scipy.sparse import csr_matrix
import joblib
from typing import List, Tuple, Optional
import warnings
warnings.filterwarnings('ignore')

class CollaborativeFiltering:
    """
    Collaborative filtering recommendation system with user-based and item-based methods
    """
    
    def __init__(self, method: str = 'user_based', n_factors: int = 50):
        """
        Initialize collaborative filtering model
        
        Args:
            method: 'user_based' or 'item_based'
            n_factors: Number of factors for SVD (if using matrix factorization)
        """
        self.method = method
        self.n_factors = n_factors
        self.user_item_matrix = None
        self.item_user_matrix = None
        self.similarity_matrix = None
        self.user_ids = None
        self.item_ids = None
        self.user_index_map = {}
        self.item_index_map = {}
        self.svd_model = None
        
    def fit(self, interactions_df: pd.DataFrame) -> 'CollaborativeFiltering':
        """
        Train the collaborative filtering model
        
        Args:
            interactions_df: DataFrame with user_id, product_id, rating columns
            
        Returns:
            self: Trained model instance
        """
        # Create user-item matrix
        self.user_item_matrix = interactions_df.pivot_table(
            index='user_id',
            columns='product_id',
            values='rating',
            fill_value=0
        )
        
        self.user_ids = self.user_item_matrix.index.tolist()
        self.item_ids = self.user_item_matrix.columns.tolist()
        
        # Create index maps for faster lookups
        self.user_index_map = {user: idx for idx, user in enumerate(self.user_ids)}
        self.item_index_map = {item: idx for idx, item in enumerate(self.item_ids)}
        
        # Apply SVD for dimensionality reduction
        if self.method == 'svd':
            self._apply_svd()
        else:
            # Compute similarity matrix
            if self.method == 'user_based':
                self.similarity_matrix = cosine_similarity(self.user_item_matrix)
            else:  # item_based
                self.item_user_matrix = self.user_item_matrix.T
                self.similarity_matrix = cosine_similarity(self.item_user_matrix)
        
        return self
    
    def _apply_svd(self):
        """Apply Singular Value Decomposition for matrix factorization"""
        self.svd_model = TruncatedSVD(n_components=self.n_factors, random_state=42)
        user_factors = self.svd_model.fit_transform(self.user_item_matrix)
        item_factors = self.svd_model.components_.T
        
        # Compute similarity in the latent space
        self.similarity_matrix = cosine_similarity(user_factors)
        self.item_similarity = cosine_similarity(item_factors)
    
    def predict_ratings(self, user_id: str, n_recommendations: int = 10) -> List[Tuple[str, float]]:
        """
        Predict ratings for unrated items for a user
        
        Args:
            user_id: User identifier
            n_recommendations: Number of recommendations to return
            
        Returns:
            List of (item_id, predicted_rating) tuples
        """
        if user_id not in self.user_index_map:
            return []
        
        user_idx = self.user_index_map[user_id]
        user_ratings = self.user_item_matrix.iloc[user_idx].values
        
        # Get unrated items
        unrated_indices = np.where(user_ratings == 0)[0]
        
        if len(unrated_indices) == 0:
            return []
        
        if self.method == 'user_based':
            predictions = self._predict_user_based(user_idx, unrated_indices)
        elif self.method == 'item_based':
            predictions = self._predict_item_based(user_idx, unrated_indices)
        else:  # svd
            predictions = self._predict_svd(user_idx, unrated_indices)
        
        # Sort by predicted rating and return top N
        predictions.sort(key=lambda x: x[1], reverse=True)
        return predictions[:n_recommendations]
    
    def _predict_user_based(self, user_idx: int, unrated_indices: np.ndarray) -> List[Tuple[str, float]]:
        """
        User-based collaborative filtering prediction
        
        Args:
            user_idx: Index of the user in the matrix
            unrated_indices: Indices of unrated items
            
        Returns:
            List of (item_id, rating) tuples
        """
        # Get similar users (top 10 excluding self)
        similar_users = self.similarity_matrix[user_idx]
        similar_users = similar_users.argsort()[::-1][1:11]
        
        predictions = []
        for item_idx in unrated_indices:
            weighted_sum = 0
            similarity_sum = 0
            
            for sim_user_idx in similar_users:
                rating = self.user_item_matrix.iloc[sim_user_idx, item_idx]
                if rating > 0:
                    weight = self.similarity_matrix[user_idx][sim_user_idx]
                    weighted_sum += weight * rating
                    similarity_sum += weight
            
            if similarity_sum > 0:
                predicted_rating = weighted_sum / similarity_sum
                item_id = self.item_ids[item_idx]
                predictions.append((item_id, predicted_rating))
        
        return predictions
    
    def _predict_item_based(self, user_idx: int, unrated_indices: np.ndarray) -> List[Tuple[str, float]]:
        """
        Item-based collaborative filtering prediction
        
        Args:
            user_idx: Index of the user in the matrix
            unrated_indices: Indices of unrated items
            
        Returns:
            List of (item_id, rating) tuples
        """
        user_ratings = self.user_item_matrix.iloc[user_idx].values
        
        predictions = []
        for item_idx in unrated_indices:
            # Find items similar to target item
            similar_items = self.similarity_matrix[item_idx]
            similar_items = similar_items.argsort()[::-1][1:11]
            
            weighted_sum = 0
            similarity_sum = 0
            
            for sim_item_idx in similar_items:
                rating = user_ratings[sim_item_idx]
                if rating > 0:
                    weight = self.similarity_matrix[item_idx][sim_item_idx]
                    weighted_sum += weight * rating
                    similarity_sum += weight
            
            if similarity_sum > 0:
                predicted_rating = weighted_sum / similarity_sum
                item_id = self.item_ids[item_idx]
                predictions.append((item_id, predicted_rating))
        
        return predictions
    
    def _predict_svd(self, user_idx: int, unrated_indices: np.ndarray) -> List[Tuple[str, float]]:
        """
        SVD-based matrix factorization prediction
        
        Args:
            user_idx: Index of the user in the matrix
            unrated_indices: Indices of unrated items
            
        Returns:
            List of (item_id, rating) tuples
        """
        # Get user factors and item factors
        user_factors = self.svd_model.transform(self.user_item_matrix.iloc[[user_idx]])
        
        predictions = []
        for item_idx in unrated_indices:
            item_factors = self.svd_model.components_[:, item_idx].reshape(1, -1)
            predicted_rating = np.dot(user_factors, item_factors.T)[0][0]
            
            # Clip rating to valid range
            predicted_rating = max(1.0, min(5.0, predicted_rating))
            item_id = self.item_ids[item_idx]
            predictions.append((item_id, predicted_rating))
        
        return predictions
    
    def predict_batch(self, user_ids: List[str], n_recommendations: int = 10) -> dict:
        """
        Generate recommendations for multiple users
        
        Args:
            user_ids: List of user IDs
            n_recommendations: Number of recommendations per user
            
        Returns:
            Dictionary mapping user_id to list of recommendations
        """
        recommendations = {}
        for user_id in user_ids:
            recs = self.predict_ratings(user_id, n_recommendations)
            recommendations[user_id] = recs
        return recommendations
    
    def save_model(self, model_path: str):
        """
        Save the model to disk
        
        Args:
            model_path: Path where model should be saved
        """
        model_data = {
            'user_item_matrix': self.user_item_matrix,
            'similarity_matrix': self.similarity_matrix,
            'user_ids': self.user_ids,
            'item_ids': self.item_ids,
            'user_index_map': self.user_index_map,
            'item_index_map': self.item_index_map,
            'method': self.method,
            'n_factors': self.n_factors,
            'svd_model': self.svd_model
        }
        joblib.dump(model_data, model_path)
    
    def load_model(self, model_path: str):
        """
        Load the model from disk
        
        Args:
            model_path: Path to saved model
        """
        model_data = joblib.load(model_path)
        self.user_item_matrix = model_data['user_item_matrix']
        self.similarity_matrix = model_data['similarity_matrix']
        self.user_ids = model_data['user_ids']
        self.item_ids = model_data['item_ids']
        self.user_index_map = model_data['user_index_map']
        self.item_index_map = model_data['item_index_map']
        self.method = model_data['method']
        self.n_factors = model_data.get('n_factors', 50)
        self.svd_model = model_data.get('svd_model', None)
    
    def get_similar_users(self, user_id: str, n_users: int = 5) -> List[Tuple[str, float]]:
        """
        Find similar users
        
        Args:
            user_id: Target user ID
            n_users: Number of similar users to return
            
        Returns:
            List of (user_id, similarity_score) tuples
        """
        if user_id not in self.user_index_map:
            return []
        
        user_idx = self.user_index_map[user_id]
        similarities = self.similarity_matrix[user_idx]
        similar_indices = similarities.argsort()[::-1][1:n_users+1]
        
        similar_users = []
        for idx in similar_indices:
            similar_users.append((self.user_ids[idx], similarities[idx]))
        
        return similar_users
    
    def get_similar_items(self, item_id: str, n_items: int = 5) -> List[Tuple[str, float]]:
        """
        Find similar items
        
        Args:
            item_id: Target item ID
            n_items: Number of similar items to return
            
        Returns:
            List of (item_id, similarity_score) tuples
        """
        if item_id not in self.item_index_map:
            return []
        
        item_idx = self.item_index_map[item_id]
        if self.method == 'user_based' or self.method == 'svd':
            # Need to compute item similarities
            item_similarities = cosine_similarity(self.user_item_matrix.T)
            similarities = item_similarities[item_idx]
        else:
            similarities = self.similarity_matrix[item_idx]
        
        similar_indices = similarities.argsort()[::-1][1:n_items+1]
        
        similar_items = []
        for idx in similar_indices:
            similar_items.append((self.item_ids[idx], similarities[idx]))
        
        return similar_items