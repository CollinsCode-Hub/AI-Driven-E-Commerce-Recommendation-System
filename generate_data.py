# generate_data.py
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import random
from pathlib import Path

# Set seeds for reproducibility
np.random.seed(42)
random.seed(42)

def generate_data():
    """Generate all synthetic data files"""
    
    # Create directories
    Path('data/raw').mkdir(parents=True, exist_ok=True)
    
    # Generate users
    n_users = 1000
    locations = ['US', 'UK', 'CA', 'AU', 'IN', 'DE', 'FR', 'JP', 'BR']
    genders = ['M', 'F', 'Non-binary']
    
    users = pd.DataFrame({
        'user_id': [f'U{i:04d}' for i in range(1, n_users + 1)],
        'age': np.random.randint(18, 70, n_users),
        'gender': np.random.choice(genders, n_users, p=[0.48, 0.48, 0.04]),
        'location': np.random.choice(locations, n_users),
        'signup_date': [datetime.now() - timedelta(days=random.randint(1, 730)) for _ in range(n_users)]
    })
    
    # Generate products
    n_products = 500
    categories = ['Electronics', 'Clothing', 'Books', 'Home', 'Sports', 'Toys', 'Beauty']
    brands = ['Apple', 'Samsung', 'Sony', 'Nike', 'Adidas', 'Amazon', 'Google', 'Microsoft']
    
    product_names = {
        'Electronics': ['Smartphone', 'Laptop', 'Tablet', 'Headphones', 'Smartwatch'],
        'Clothing': ['T-Shirt', 'Jeans', 'Jacket', 'Sweater', 'Dress', 'Shoes'],
        'Books': ['Novel', 'Textbook', 'Cookbook', 'Biography', 'Self-Help'],
        'Home': ['Sofa', 'Table', 'Chair', 'Lamp', 'Cushion', 'Rug'],
        'Sports': ['Ball', 'Racket', 'Bike', 'Gym Equipment', 'Shoes'],
        'Toys': ['Doll', 'Action Figure', 'Board Game', 'Puzzle'],
        'Beauty': ['Moisturizer', 'Cleanser', 'Makeup', 'Perfume', 'Haircare']
    }
    
    products_data = {
        'product_id': [f'P{i:04d}' for i in range(1, n_products + 1)],
        'name': [],
        'category': [],
        'brand': [],
        'price': [],
        'rating': [],
        'stock': [],
        'description': []
    }
    
    for i in range(n_products):
        category = np.random.choice(categories)
        name_prefix = np.random.choice(product_names[category])
        products_data['category'].append(category)
        products_data['name'].append(f"{name_prefix} {i+1}")
        products_data['brand'].append(np.random.choice(brands))
        products_data['price'].append(round(float(np.random.uniform(10, 500)), 2))
        products_data['rating'].append(round(float(np.random.uniform(1, 5)), 1))
        products_data['stock'].append(int(np.random.randint(0, 100)))
        products_data['description'].append(f"High-quality {name_prefix.lower()} from a trusted brand.")
    
    products = pd.DataFrame(products_data)
    
    # Generate interactions
    n_interactions = 10000
    user_ids = users['user_id'].tolist()
    product_ids = products['product_id'].tolist()
    
    product_popularity = np.random.exponential(scale=1.0, size=len(product_ids))
    product_popularity = product_popularity / product_popularity.sum()
    
    interactions_data = []
    for _ in range(n_interactions):
        user_id = random.choice(user_ids)
        product_id = np.random.choice(product_ids, p=product_popularity)
        
        base_rating = np.random.normal(3.5, 1.0)
        rating = int(round(np.clip(base_rating + np.random.normal(0, 0.5), 1, 5)))
        
        purchase_prob = min(0.8, rating / 6.0)
        purchase = 1 if np.random.random() < purchase_prob else 0
        
        days_ago = np.random.randint(0, 180)
        timestamp = datetime.now() - timedelta(days=days_ago)
        
        interactions_data.append({
            'user_id': user_id,
            'product_id': product_id,
            'rating': rating,
            'purchase': purchase,
            'timestamp': timestamp
        })
    
    interactions = pd.DataFrame(interactions_data)
    
    # Save all data
    users.to_csv('data/raw/users.csv', index=False)
    products.to_csv('data/raw/products.csv', index=False)
    interactions.to_csv('data/raw/interactions.csv', index=False)
    
    print("✅ Data generated successfully!")
    print(f"📊 Users: {len(users)}")
    print(f"📦 Products: {len(products)}")
    print(f"🔄 Interactions: {len(interactions)}")

if __name__ == "__main__":
    generate_data()