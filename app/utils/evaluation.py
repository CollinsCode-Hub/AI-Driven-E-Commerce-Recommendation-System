"""
Model Evaluation Module
Evaluates recommendation system performance
"""

import pandas as pd
import numpy as np
from sklearn.metrics import mean_squared_error, mean_absolute_error
from typing import Dict, List, Tuple, Optional
import warnings
warnings.filterwarnings('ignore')

class ModelEvaluator:
    """
    Comprehensive model evaluation for recommendation systems
    """
    
    def __init__(self):
        """Initialize evaluator"""
        self.metrics = {}
        
    def evaluate_predictions(
        self,
        actual: List[float],
        predicted: List[float]
    ) -> Dict[str, float]:
        """
        Evaluate rating predictions
        
        Args:
            actual: Actual ratings
            predicted: Predicted ratings
            
        Returns:
            Dictionary of evaluation metrics
        """
        actual = np.array(actual)
        predicted = np.array(predicted)
        
        # Remove NaN values
        mask = ~np.isnan(actual) & ~np.isnan(predicted)
        actual = actual[mask]
        predicted = predicted[mask]
        
        if len(actual) == 0:
            return {
                'rmse': float('nan'),
                'mae': float('nan'),
                'mse': float('nan')
            }
        
        metrics = {
            'rmse': np.sqrt(mean_squared_error(actual, predicted)),
            'mae': mean_absolute_error(actual, predicted),
            'mse': mean_squared_error(actual, predicted)
        }
        
        return metrics
    
    def evaluate_recommendations(
        self,
        recommended_items: List[str],
        actual_items: List[str],
        k: int = 10
    ) -> Dict[str, float]:
        """
        Evaluate recommendation quality using ranking metrics
        
        Args:
            recommended_items: List of recommended item IDs
            actual_items: List of actual items (ground truth)
            k: K value for precision@k and recall@k
            
        Returns:
            Dictionary of evaluation metrics
        """
        # Convert to sets for easier computation
        recommended_set = set(recommended_items[:k])
        actual_set = set(actual_items)
        
        if len(actual_set) == 0:
            return {
                'precision': 0.0,
                'recall': 0.0,
                'f1_score': 0.0
            }
        
        # Compute intersection
        intersection = recommended_set & actual_set
        
        # Precision@k
        precision = len(intersection) / k if k > 0 else 0
        
        # Recall@k
        recall = len(intersection) / len(actual_set) if len(actual_set) > 0 else 0
        
        # F1-score
        if precision + recall > 0:
            f1_score = 2 * precision * recall / (precision + recall)
        else:
            f1_score = 0.0
        
        return {
            'precision': precision,
            'recall': recall,
            'f1_score': f1_score
        }
    
    def evaluate_ranking(
        self,
        recommendations: Dict[str, List[str]],
        ground_truth: Dict[str, List[str]],
        k: int = 10
    ) -> Dict[str, float]:
        """
        Evaluate ranking quality across multiple users
        
        Args:
            recommendations: Dictionary mapping user_id to recommended items
            ground_truth: Dictionary mapping user_id to actual items
            k: K value for ranking metrics
            
        Returns:
            Dictionary of average metrics
        """
        precisions = []
        recalls = []
        ndcgs = []
        mrr = []
        
        for user_id, rec_list in recommendations.items():
            if user_id not in ground_truth:
                continue
            
            actual_items = ground_truth[user_id]
            
            # Compute precision and recall
            metrics = self.evaluate_recommendations(
                rec_list,
                actual_items,
                k
            )
            precisions.append(metrics['precision'])
            recalls.append(metrics['recall'])
            
            # Compute NDCG
            ndcg = self._compute_ndcg(rec_list, actual_items, k)
            ndcgs.append(ndcg)
            
            # Compute MRR
            mrr_score = self._compute_mrr(rec_list, actual_items)
            mrr.append(mrr_score)
        
        # Average metrics
        avg_metrics = {
            'precision': np.mean(precisions) if precisions else 0,
            'recall': np.mean(recalls) if recalls else 0,
            'ndcg': np.mean(ndcgs) if ndcgs else 0,
            'mrr': np.mean(mrr) if mrr else 0
        }
        
        return avg_metrics
    
    def _compute_ndcg(
        self,
        recommended: List[str],
        actual: List[str],
        k: int
    ) -> float:
        """
        Compute Normalized Discounted Cumulative Gain (NDCG)
        
        Args:
            recommended: List of recommended items
            actual: List of actual items
            k: K value
            
        Returns:
            NDCG score
        """
        actual_set = set(actual)
        
        # DCG
        dcg = 0.0
        for i, item in enumerate(recommended[:k]):
            if item in actual_set:
                dcg += 1.0 / np.log2(i + 2)
        
        # IDCG (ideal DCG)
        ideal_length = min(k, len(actual))
        idcg = 0.0
        for i in range(ideal_length):
            idcg += 1.0 / np.log2(i + 2)
        
        # NDCG
        ndcg = dcg / idcg if idcg > 0 else 0.0
        
        return ndcg
    
    def _compute_mrr(
        self,
        recommended: List[str],
        actual: List[str]
    ) -> float:
        """
        Compute Mean Reciprocal Rank (MRR)
        
        Args:
            recommended: List of recommended items
            actual: List of actual items
            
        Returns:
            MRR score
        """
        actual_set = set(actual)
        
        for i, item in enumerate(recommended, 1):
            if item in actual_set:
                return 1.0 / i
        
        return 0.0
    
    def evaluate_hybrid_model(
        self,
        model,
        test_interactions: pd.DataFrame,
        users_df: pd.DataFrame,
        products_df: pd.DataFrame,
        k: int = 10
    ) -> Dict[str, float]:
        """
        Comprehensive evaluation of hybrid model
        
        Args:
            model: Trained hybrid model
            test_interactions: Test interactions DataFrame
            users_df: User DataFrame
            products_df: Product DataFrame
            k: K value for ranking metrics
            
        Returns:
            Dictionary of all evaluation metrics
        """
        # Get all metrics
        results = {}
        
        # Rating prediction metrics
        if 'rating' in test_interactions.columns:
            predictions = []
            actual = []
            
            for _, row in test_interactions.iterrows():
                user_id = row['user_id']
                product_id = row['product_id']
                
                # Get predicted rating
                pred_ratings = model.collaborative.predict_ratings(user_id, 1)
                if pred_ratings:
                    pred_product, pred_rating = pred_ratings[0]
                    if pred_product == product_id:
                        predictions.append(pred_rating)
                        actual.append(row['rating'])
            
            if predictions:
                rating_metrics = self.evaluate_predictions(actual, predictions)
                results.update(rating_metrics)
        
        # Ranking metrics
        # Group test interactions by user
        user_interactions = {}
        for _, row in test_interactions.iterrows():
            user_id = row['user_id']
            if user_id not in user_interactions:
                user_interactions[user_id] = []
            user_interactions[user_id].append(row['product_id'])
        
        # Get recommendations for each user
        recommendations = {}
        for user_id, actual_items in user_interactions.items():
            # Get user's purchased items for content-based
            user_purchases = test_interactions[
                (test_interactions['user_id'] == user_id) &
                (test_interactions['purchase'] == 1)
            ]['product_id'].tolist()
            
            recs = model.get_user_recommendations(
                user_id,
                user_purchases,
                k
            )
            recommendations[user_id] = [item for item, _ in recs]
        
        # Compute ranking metrics
        ranking_metrics = self.evaluate_ranking(
            recommendations,
            user_interactions,
            k
        )
        results.update(ranking_metrics)
        
        # Additional metrics
        if results:
            # F1 Score
            if 'precision' in results and 'recall' in results:
                p = results['precision']
                r = results['recall']
                if p + r > 0:
                    results['f1'] = 2 * p * r / (p + r)
                else:
                    results['f1'] = 0.0
            
            # Combined score
            weights = {
                'rmse': -1,  # Lower is better
                'precision': 1,  # Higher is better
                'recall': 1,
                'ndcg': 1,
                'mrr': 1
            }
            
            weighted_score = 0
            for metric, weight in weights.items():
                if metric in results and not np.isnan(results[metric]):
                    # Normalize metrics to [0, 1] range
                    if metric == 'rmse':
                        normalized = max(0, 1 - results[metric] / 5.0)
                    else:
                        normalized = results[metric]
                    weighted_score += weight * normalized
            
            results['combined_score'] = weighted_score / len(weights)
        
        self.metrics = results
        return results
    
    def get_metrics_summary(self) -> Dict[str, float]:
        """
        Get summary of all evaluation metrics
        
        Returns:
            Dictionary of metrics
        """
        if not self.metrics:
            return {}
        
        summary = {}
        
        # Extract key metrics
        key_metrics = ['rmse', 'mae', 'precision', 'recall', 'f1', 'ndcg', 'mrr']
        for metric in key_metrics:
            if metric in self.metrics:
                summary[metric] = round(self.metrics[metric], 4)
        
        return summary
    
    def print_metrics(self):
        """Print evaluation metrics in a readable format"""
        if not self.metrics:
            print("No metrics available. Run evaluation first.")
            return
        
        print("=" * 50)
        print("MODEL EVALUATION METRICS")
        print("=" * 50)
        
        # Rating prediction metrics
        if 'rmse' in self.metrics:
            print(f"RMSE: {self.metrics['rmse']:.4f}")
            print(f"MAE: {self.metrics['mae']:.4f}")
        
        # Ranking metrics
        if 'precision' in self.metrics:
            print(f"\nPrecision@10: {self.metrics['precision']:.4f}")
            print(f"Recall@10: {self.metrics['recall']:.4f}")
            print(f"F1-Score: {self.metrics['f1']:.4f}")
            print(f"NDCG: {self.metrics['ndcg']:.4f}")
            print(f"MRR: {self.metrics['mrr']:.4f}")
        
        if 'combined_score' in self.metrics:
            print(f"\nCombined Score: {self.metrics['combined_score']:.4f}")
        
        print("=" * 50)