# app/utils/data_loader.py

import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import random
import os
from pathlib import Path
from typing import Optional, Tuple
import warnings
warnings.filterwarnings('ignore')

class DataLoader:
    """
    Data loader for the recommendation system
    Supports loading from CSV files and generating synthetic data
    """
    
    def __init__(self, data_dir: str = 'data/'):
        """
        Initialize data loader
        
        Args:
            data_dir: Base directory for data files
        """
        self.data_dir = Path(data_dir)
        self.raw_dir = self.data_dir / 'raw'
        self.processed_dir = self.data_dir / 'processed'
        
        # Create directories if they don't exist
        self.raw_dir.mkdir(parents=True, exist_ok=True)
        self.processed_dir.mkdir(parents=True, exist_ok=True)
        
        # Set random seed for reproducibility
        np.random.seed(42)
        random.seed(42)
    
    def load_users(self) -> pd.DataFrame:
        """
        Load user data from CSV or generate synthetic data
        
        Returns:
            DataFrame with user information
        """
        user_path = self.raw_dir / 'users.csv'
        
        if user_path.exists():
            users = pd.read_csv(user_path)
        else:
            users = self._generate_users()
            users.to_csv(user_path, index=False)
        
        return users
    
    def load_products(self) -> pd.DataFrame:
        """
        Load product data from CSV or generate synthetic data
        
        Returns:
            DataFrame with product information
        """
        product_path = self.raw_dir / 'products.csv'
        
        if product_path.exists():
            products = pd.read_csv(product_path)
        else:
            products = self._generate_products()
            products.to_csv(product_path, index=False)
        
        return products
    
    def load_interactions(self) -> pd.DataFrame:
        """
        Load interaction data from CSV or generate synthetic data
        
        Returns:
            DataFrame with user-product interactions
        """
        interaction_path = self.raw_dir / 'interactions.csv'
        
        if interaction_path.exists():
            interactions = pd.read_csv(interaction_path)
        else:
            # Load users and products to generate realistic interactions
            users = self.load_users()
            products = self.load_products()
            interactions = self._generate_interactions(users, products)
            interactions.to_csv(interaction_path, index=False)
        
        return interactions
    
    def load_all_data(self) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
        """
        Load all datasets
        
        Returns:
            Tuple of (users, products, interactions) DataFrames
        """
        users = self.load_users()
        products = self.load_products()
        interactions = self.load_interactions()
        
        return users, products, interactions
    
    def _generate_users(self, n_users: int = 1000) -> pd.DataFrame:
        """
        Generate synthetic user data
        
        Args:
            n_users: Number of users to generate
            
        Returns:
            DataFrame with user data
        """
        locations = ['US', 'UK', 'CA', 'AU', 'IN', 'DE', 'FR', 'JP', 'BR']
        genders = ['M', 'F', 'Non-binary']
        
        # Generate data as lists
        user_ids = [f'U{i:04d}' for i in range(1, n_users + 1)]
        ages = np.random.randint(18, 70, n_users).tolist()
        genders_list = np.random.choice(genders, n_users, p=[0.48, 0.48, 0.04]).tolist()
        locations_list = np.random.choice(locations, n_users).tolist()
        signup_dates = [
            datetime.now() - timedelta(days=random.randint(1, 730))
            for _ in range(n_users)
        ]
        
        users = {
            'user_id': user_ids,
            'age': ages,
            'gender': genders_list,
            'location': locations_list,
            'signup_date': signup_dates
        }
        
        df = pd.DataFrame(users)
        return df
    
    def _generate_products(self, n_products: int = 500) -> pd.DataFrame:
        """
        Generate synthetic product data
        
        Args:
            n_products: Number of products to generate
            
        Returns:
            DataFrame with product data
        """
        categories = ['Electronics', 'Clothing', 'Books', 'Home', 'Sports', 'Toys', 'Beauty']
        brands = ['Apple', 'Samsung', 'Sony', 'Nike', 'Adidas', 'Amazon', 'Google', 'Microsoft']
        
        product_names = {
            'Electronics': ['Smartphone', 'Laptop', 'Tablet', 'Headphones', 'Smartwatch', 'Camera'],
            'Clothing': ['T-Shirt', 'Jeans', 'Jacket', 'Sweater', 'Dress', 'Shoes'],
            'Books': ['Novel', 'Textbook', 'Cookbook', 'Biography', 'Self-Help', 'Science'],
            'Home': ['Sofa', 'Table', 'Chair', 'Lamp', 'Cushion', 'Rug'],
            'Sports': ['Ball', 'Racket', 'Bike', 'Gym Equipment', 'Shoes', 'Watch'],
            'Toys': ['Doll', 'Action Figure', 'Board Game', 'Puzzle', 'Stuffed Animal'],
            'Beauty': ['Moisturizer', 'Cleanser', 'Makeup', 'Perfume', 'Haircare', 'Skincare']
        }
        
        # Initialize lists
        product_ids = [f'P{i:04d}' for i in range(1, n_products + 1)]
        names = []
        categories_list = []
        brands_list = []
        prices = []
        ratings = []
        stocks = []
        descriptions = []
        
        for i in range(n_products):
            category = np.random.choice(categories)
            name_prefix = np.random.choice(product_names[category])
            categories_list.append(category)
            names.append(f"{name_prefix} {i+1}")
            brands_list.append(np.random.choice(brands))
            
            # Fix: Use float() and round() properly
            price = round(float(np.random.uniform(10, 500)), 2)
            prices.append(price)
            
            # Fix: Convert to float and round to 1 decimal
            rating = round(float(np.random.uniform(1, 5)), 1)
            ratings.append(rating)
            
            stocks.append(int(np.random.randint(0, 100)))
            descriptions.append(
                f"High-quality {name_prefix.lower()} from a trusted brand. "
                f"Perfect for {category.lower()} enthusiasts."
            )
        
        products = {
            'product_id': product_ids,
            'name': names,
            'category': categories_list,
            'brand': brands_list,
            'price': prices,
            'rating': ratings,
            'stock': stocks,
            'description': descriptions
        }
        
        df = pd.DataFrame(products)
        return df
    
    def _generate_interactions(
        self,
        users_df: pd.DataFrame,
        products_df: pd.DataFrame,
        n_interactions: int = 10000
    ) -> pd.DataFrame:
        """
        Generate synthetic interaction data
        
        Args:
            users_df: User DataFrame
            products_df: Product DataFrame
            n_interactions: Number of interactions to generate
            
        Returns:
            DataFrame with interaction data
        """
        user_ids_list = users_df['user_id'].tolist()
        product_ids_list = products_df['product_id'].tolist()
        
        # Create product popularity distribution
        product_popularity = np.random.exponential(scale=1.0, size=len(product_ids_list))
        product_popularity = product_popularity / product_popularity.sum()
        
        interactions = []
        
        for _ in range(n_interactions):
            user_id = random.choice(user_ids_list)
            
            # Select product based on popularity
            product_id = np.random.choice(
                product_ids_list,
                p=product_popularity
            )
            
            # Generate rating based on product popularity
            base_rating = np.random.normal(3.5, 1.0)
            rating = np.clip(base_rating + np.random.normal(0, 0.5), 1, 5)
            rating = int(round(rating))  # Convert to integer rating
            
            # Determine if purchase occurred
            purchase_prob = min(0.8, rating / 6.0)
            purchase = 1 if np.random.random() < purchase_prob else 0
            
            # Generate timestamp
            days_ago = np.random.randint(0, 180)
            timestamp = datetime.now() - timedelta(days=days_ago)
            
            interaction = {
                'user_id': user_id,
                'product_id': product_id,
                'rating': rating,
                'purchase': purchase,
                'timestamp': timestamp
            }
            interactions.append(interaction)
        
        df = pd.DataFrame(interactions)
        return df
    
    def save_data(
        self,
        users: pd.DataFrame,
        products: pd.DataFrame,
        interactions: pd.DataFrame
    ):
        """
        Save data to CSV files
        
        Args:
            users: User DataFrame
            products: Product DataFrame
            interactions: Interaction DataFrame
        """
        users.to_csv(self.raw_dir / 'users.csv', index=False)
        products.to_csv(self.raw_dir / 'products.csv', index=False)
        interactions.to_csv(self.raw_dir / 'interactions.csv', index=False)