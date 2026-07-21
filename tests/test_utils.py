"""
Unit tests for utility functions
"""

import unittest
import pandas as pd
import numpy as np
from app.utils.data_loader import DataLoader
from app.utils.preprocessing import DataPreprocessor
from app.utils.evaluation import ModelEvaluator

class TestDataLoader(unittest.TestCase):
    """Test data loader functionality"""
    
    def setUp(self):
        self.loader = DataLoader(data_dir='test_data/')
    
    def test_generate_users(self):
        """Test user data generation"""
        users = self.loader._generate_users(n_users=10)
        self.assertEqual(len(users), 10)
        self.assertIn('user_id', users.columns)
        self.assertIn('age', users.columns)
        self.assertIn('gender', users.columns)
    
    def test_generate_products(self):
        """Test product data generation"""
        products = self.loader._generate_products(n_products=10)
        self.assertEqual(len(products), 10)
        self.assertIn('product_id', products.columns)
        self.assertIn('name', products.columns)
        self.assertIn('category', products.columns)

class TestDataPreprocessor(unittest.TestCase):
    """Test data preprocessing"""
    
    def setUp(self):
        self.preprocessor = DataPreprocessor()
        self.interactions = pd.DataFrame({
            'user_id': ['U1', 'U1', 'U2', 'U2', 'U3', 'U3', 'U4'],
            'product_id': ['P1', 'P2', 'P1', 'P3', 'P2', 'P3', 'P1'],
            'rating': [5, 4, 3, 5, 4, 3, 5]
        })
    
    def test_preprocess_interactions(self):
        """Test interaction preprocessing"""
        processed = self.preprocessor.preprocess_interactions(self.interactions)
        self.assertIsInstance(processed, pd.DataFrame)
        self.assertIn('rating_normalized', processed.columns)
    
    def test_split_data(self):
        """Test data splitting"""
        train, test = self.preprocessor.split_data(
            self.interactions,
            test_size=0.2,
            random_state=42
        )
        self.assertIsInstance(train, pd.DataFrame)
        self.assertIsInstance(test, pd.DataFrame)
        self.assertLessEqual(len(test), len(train))

class TestModelEvaluator(unittest.TestCase):
    """Test model evaluation"""
    
    def setUp(self):
        self.evaluator = ModelEvaluator()
        self.actual = [5, 4, 3, 5, 4]
        self.predicted = [4.5, 3.8, 3.2, 4.8, 3.9]
    
    def test_evaluate_predictions(self):
        """Test prediction evaluation"""
        metrics = self.evaluator.evaluate_predictions(
            self.actual,
            self.predicted
        )
        self.assertIn('rmse', metrics)
        self.assertIn('mae', metrics)
        self.assertGreater(metrics['rmse'], 0)
    
    def test_evaluate_recommendations(self):
        """Test recommendation evaluation"""
        recommended = ['P1', 'P2', 'P3', 'P4', 'P5']
        actual = ['P1', 'P3', 'P6', 'P7']
        metrics = self.evaluator.evaluate_recommendations(
            recommended,
            actual,
            k=5
        )
        self.assertIn('precision', metrics)
        self.assertIn('recall', metrics)
        self.assertIn('f1_score', metrics)

if __name__ == '__main__':
    unittest.main()