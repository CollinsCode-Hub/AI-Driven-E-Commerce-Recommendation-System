# fix_data.py
import pandas as pd
import numpy as np
from pathlib import Path
import shutil

def fix_data():
    """Delete corrupted data and regenerate it"""
    
    # Delete existing data
    data_path = Path('data/raw')
    if data_path.exists():
        shutil.rmtree(data_path)
        print("🗑️ Deleted old data")
    
    # Import and run the data generator
    from app.utils.data_loader import DataLoader
    
    loader = DataLoader()
    users = loader._generate_users()
    products = loader._generate_products()
    interactions = loader._generate_interactions(users, products)
    
    loader.save_data(users, products, interactions)
    
    print("✅ Data regenerated successfully!")
    print(f"📊 Users: {len(users)}")
    print(f"📦 Products: {len(products)}")
    print(f"🔄 Interactions: {len(interactions)}")

if __name__ == "__main__":
    fix_data()