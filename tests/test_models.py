"""
Unit tests for recommendation models
"""

import unittest
import pandas as pd
import numpy as np
from app.models.collaborative import CollaborativeFiltering
from app.models.content_based import ContentBasedFiltering
from app.models.hybrid import HybridRecommender

class TestCollaborativeFiltering(unittest.TestCase):
    """Test collaborative filtering model"""
    
    def setUp(self):
        """Set up test data"""
        self.interactions = pd.DataFrame({
            'user_id': ['U1', 'U1', 'U2', 'U2', 'U3', 'U3', 'U4', 'U4'],
            'product_id': ['P1', 'P2', 'P1', 'P3', 'P2', 'P3', 'P1', 'P4'],
            'rating': [5, 4, 3, 5, 4, 3, 2, 5]
        })
        self.model = CollaborativeFiltering(method='user_based')
    
    def test_fit(self):
        """Test model fitting"""
        self.model.fit(self.interactions)
        self.assertIsNotNone(self.model.user_item_matrix)
        self.assertIsNotNone(self.model.similarity_matrix)
        self.assertEqual(len(self.model.user_ids), 4)
        self.assertEqual(len(self.model.item_ids), 4)
    
    def test_predict_ratings(self):
        """Test rating prediction"""
        self.model.fit(self.interactions)
        recommendations = self.model.predict_ratings('U1', n_recommendations=2)
        self.assertIsInstance(recommendations, list)
        if recommendations:
            self.assertEqual(len(recommendations[0]), 2)
    
    def test_similar_users(self):
        """Test finding similar users"""
        self.model.fit(self.interactions)
        similar_users = self.model.get_similar_users('U1', n_users=2)
        self.assertIsInstance(similar_users, list)
        if similar_users:
            self.assertEqual(len(similar_users[0]), 2)

class TestContentBasedFiltering(unittest.TestCase):
    """Test content-based filtering model"""
    
    def setUp(self):
        """Set up test data"""
        self.products = pd.DataFrame({
            'product_id': ['P1', 'P2', 'P3', 'P4'],
            'name': ['Laptop Pro', 'Smartphone X', 'Tablet S', 'Gaming Laptop'],
            'category': ['Electronics', 'Electronics', 'Electronics', 'Electronics'],
            'brand': ['Dell', 'Apple', 'Samsung', 'Dell'],
            'price': [1200, 999, 599, 1499],
            'rating': [4.5, 4.8, 4.2, 4.6]
        })
        self.model = ContentBasedFiltering()
    
    def test_fit(self):
        """Test model fitting"""
        self.model.fit(self.products)
        self.assertIsNotNone(self.model.feature_matrix)
        self.assertIsNotNone(self.model.similarity_matrix)
        self.assertEqual(len(self.model.product_ids), 4)
    
    def test_get_recommendations(self):
        """Test getting product recommendations"""
        self.model.fit(self.products)
        recommendations = self.model.get_recommendations('P1', n_recommendations=2)
        self.assertIsInstance(recommendations, list)
        if recommendations:
            self.assertIn('product_id', recommendations[0])
            self.assertIn('similarity_score', recommendations[0])

class TestHybridRecommender(unittest.TestCase):
    """Test hybrid recommendation model"""
    
    def setUp(self):
        """Set up test data"""
        self.interactions = pd.DataFrame({
            'user_id': ['U1', 'U1', 'U2', 'U2', 'U3', 'U3'],
            'product_id': ['P1', 'P2', 'P1', 'P3', 'P2', 'P3'],
            'rating': [5, 4, 3, 5, 4, 3]
        })
        self.products = pd.DataFrame({
            'product_id': ['P1', 'P2', 'P3'],
            'name': ['Laptop', 'Phone', 'Tablet'],
            'category': ['Electronics', 'Electronics', 'Electronics'],
            'brand': ['Dell', 'Apple', 'Samsung']
        })
        self.model = HybridRecommender(weight_cf=0.6, weight_cb=0.4)
    
    def test_fit(self):
        """Test model fitting"""
        self.model.fit(self.interactions, self.products)
        self.assertIsNotNone(self.model.collaborative)
        self.assertIsNotNone(self.model.content_based)
    
    def test_get_user_recommendations(self):
        """Test getting user recommendations"""
        self.model.fit(self.interactions, self.products)
        recommendations = self.model.get_user_recommendations(
            'U1',
            user_purchases=['P1', 'P2'],
            n_recommendations=2
        )
        self.assertIsInstance(recommendations, list)

if __name__ == '__main__':
    unittest.main()