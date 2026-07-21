"""
Data Preprocessing Module
Handles cleaning and preprocessing of data
"""

import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler, LabelEncoder
from typing import Tuple, Optional
import warnings
warnings.filterwarnings('ignore')

class DataPreprocessor:
    """
    Data preprocessing for the recommendation system
    """
    
    def __init__(self):
        """
        Initialize preprocessor
        """
        self.scaler = StandardScaler()
        self.label_encoders = {}
        self.is_fitted = False
        
    def preprocess_interactions(
        self,
        interactions: pd.DataFrame,
        min_ratings: int = 5,
        max_ratings: int = 1000
    ) -> pd.DataFrame:
        """
        Preprocess interaction data
        
        Args:
            interactions: Interaction DataFrame
            min_ratings: Minimum ratings per user/product
            max_ratings: Maximum ratings per user/product
            
        Returns:
            Preprocessed DataFrame
        """
        df = interactions.copy()
        
        # Remove duplicates
        df = df.drop_duplicates(subset=['user_id', 'product_id'])
        
        # Filter users with too few or too many ratings
        user_counts = df['user_id'].value_counts()
        valid_users = user_counts[
            (user_counts >= min_ratings) & (user_counts <= max_ratings)
        ].index
        df = df[df['user_id'].isin(valid_users)]
        
        # Filter products with too few ratings
        product_counts = df['product_id'].value_counts()
        valid_products = product_counts[product_counts >= min_ratings].index
        df = df[df['product_id'].isin(valid_products)]
        
        # Normalize ratings
        if 'rating' in df.columns:
            # Center ratings around 0
            df['rating_normalized'] = df['rating'] - 3.0
            # Scale ratings to [-1, 1]
            df['rating_scaled'] = df['rating'] / 5.0
        
        return df
    
    def preprocess_products(
        self,
        products: pd.DataFrame,
        normalize_prices: bool = True,
        normalize_ratings: bool = True
    ) -> pd.DataFrame:
        """
        Preprocess product data
        
        Args:
            products: Product DataFrame
            normalize_prices: Whether to normalize prices
            normalize_ratings: Whether to normalize ratings
            
        Returns:
            Preprocessed DataFrame
        """
        df = products.copy()
        
        # Handle missing values
        if 'price' in df.columns:
            df['price'] = df['price'].fillna(df['price'].median())
        
        if 'rating' in df.columns:
            df['rating'] = df['rating'].fillna(df['rating'].mean())
        
        if 'stock' in df.columns:
            df['stock'] = df['stock'].fillna(0)
        
        # Normalize numeric features
        if normalize_prices and 'price' in df.columns:
            df['price_normalized'] = (df['price'] - df['price'].min()) / (df['price'].max() - df['price'].min())
        
        if normalize_ratings and 'rating' in df.columns:
            df['rating_normalized'] = (df['rating'] - df['rating'].min()) / (df['rating'].max() - df['rating'].min())
        
        # Encode categorical features
        for col in ['category', 'brand']:
            if col in df.columns:
                le = LabelEncoder()
                df[f'{col}_encoded'] = le.fit_transform(df[col].fillna('Unknown'))
                self.label_encoders[col] = le
        
        return df
    
    def preprocess_users(
        self,
        users: pd.DataFrame,
        normalize_age: bool = True
    ) -> pd.DataFrame:
        """
        Preprocess user data
        
        Args:
            users: User DataFrame
            normalize_age: Whether to normalize age
            
        Returns:
            Preprocessed DataFrame
        """
        df = users.copy()
        
        # Handle missing values
        if 'age' in df.columns:
            df['age'] = df['age'].fillna(df['age'].median())
        
        if 'gender' in df.columns:
            df['gender'] = df['gender'].fillna('Unknown')
        
        if 'location' in df.columns:
            df['location'] = df['location'].fillna('Unknown')
        
        # Normalize age
        if normalize_age and 'age' in df.columns:
            df['age_normalized'] = (df['age'] - df['age'].min()) / (df['age'].max() - df['age'].min())
        
        # Encode categorical features
        for col in ['gender', 'location']:
            if col in df.columns:
                le = LabelEncoder()
                df[f'{col}_encoded'] = le.fit_transform(df[col].fillna('Unknown'))
                self.label_encoders[col] = le
        
        return df
    
    def create_user_item_matrix(
        self,
        interactions: pd.DataFrame,
        users: Optional[pd.DataFrame] = None,
        products: Optional[pd.DataFrame] = None,
        fill_value: float = 0.0
    ) -> pd.DataFrame:
        """
        Create user-item matrix for collaborative filtering
        
        Args:
            interactions: Interaction DataFrame
            users: User DataFrame (optional)
            products: Product DataFrame (optional)
            fill_value: Value to fill missing ratings
            
        Returns:
            User-item matrix DataFrame
        """
        # Create pivot table
        matrix = interactions.pivot_table(
            index='user_id',
            columns='product_id',
            values='rating',
            fill_value=fill_value
        )
        
        # Add missing users if provided
        if users is not None:
            missing_users = set(users['user_id']) - set(matrix.index)
            for user in missing_users:
                matrix.loc[user] = fill_value
        
        # Add missing products if provided
        if products is not None:
            missing_products = set(products['product_id']) - set(matrix.columns)
            for product in missing_products:
                matrix[product] = fill_value
        
        return matrix
    
    def split_data(
        self,
        interactions: pd.DataFrame,
        test_size: float = 0.2,
        random_state: int = 42
    ) -> Tuple[pd.DataFrame, pd.DataFrame]:
        """
        Split interaction data into train and test sets
        
        Args:
            interactions: Interaction DataFrame
            test_size: Proportion of test data
            random_state: Random seed
            
        Returns:
            Tuple of (train_df, test_df)
        """
        np.random.seed(random_state)
        
        # Group by user
        train_data = []
        test_data = []
        
        for user_id, group in interactions.groupby('user_id'):
            n = len(group)
            if n < 5:  # Minimum interactions for splitting
                train_data.append(group)
                continue
            
            # Shuffle and split
            shuffled_indices = np.random.permutation(n)
            split_idx = int(n * (1 - test_size))
            
            train_indices = shuffled_indices[:split_idx]
            test_indices = shuffled_indices[split_idx:]
            
            train_data.append(group.iloc[train_indices])
            test_data.append(group.iloc[test_indices])
        
        train_df = pd.concat(train_data, ignore_index=True)
        test_df = pd.concat(test_data, ignore_index=True) if test_data else pd.DataFrame()
        
        return train_df, test_df
    
    def encode_categorical_features(
        self,
        df: pd.DataFrame,
        columns: list
    ) -> pd.DataFrame:
        """
        Encode categorical features using label encoding
        
        Args:
            df: Input DataFrame
            columns: List of columns to encode
            
        Returns:
            DataFrame with encoded columns
        """
        df_encoded = df.copy()
        
        for col in columns:
            if col in df_encoded.columns:
                if col not in self.label_encoders:
                    self.label_encoders[col] = LabelEncoder()
                    df_encoded[col] = self.label_encoders[col].fit_transform(
                        df_encoded[col].fillna('Unknown')
                    )
                else:
                    df_encoded[col] = self.label_encoders[col].transform(
                        df_encoded[col].fillna('Unknown')
                    )
        
        return df_encoded