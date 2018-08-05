"""
Recommendation Engine using Spark MLlib
Collaborative Filtering with ALS algorithm
"""

from pyspark.sql import SparkSession
from pyspark.ml.recommendation import ALS
from pyspark.ml.evaluation import RegressionEvaluator
from pyspark.sql.functions import col, explode
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class RecommendationEngine:
    """Collaborative Filtering Recommendation System"""
    
    def __init__(self):
        self.spark = self._create_spark_session()
        self.model = None
        
    def _create_spark_session(self):
        return SparkSession.builder \
            .appName("Recommendation Engine") \
            .config("spark.sql.shuffle.partitions", "50") \
            .getOrCreate()
    
    def load_data(self, path):
        """Load user-item interaction data"""
        logger.info(f"Loading data from {path}")
        return self.spark.read.csv(path, header=True, inferSchema=True)
    
    def train_model(self, df, rank=10, max_iter=10, reg_param=0.1):
        """Train ALS model"""
        logger.info("Training ALS model...")
        
        als = ALS(
            rank=rank,
            maxIter=max_iter,
            regParam=reg_param,
            userCol="user_id",
            itemCol="product_id",
            ratingCol="rating",
            coldStartStrategy="drop",
            nonnegative=True
        )
        
        self.model = als.fit(df)
        logger.info("Model training completed")
        
    def evaluate(self, test_df):
        """Evaluate model performance"""
        logger.info("Evaluating model...")
        
        predictions = self.model.transform(test_df)
        
        evaluator = RegressionEvaluator(
            metricName="rmse",
            labelCol="rating",
            predictionCol="prediction"
        )
        
        rmse = evaluator.evaluate(predictions)
        logger.info(f"RMSE: {rmse}")
        return rmse
    
    def recommend_for_users(self, num_recommendations=10):
        """Generate recommendations for all users"""
        logger.info(f"Generating top {num_recommendations} recommendations for all users")
        return self.model.recommendForAllUsers(num_recommendations)
    
    def recommend_for_items(self, num_recommendations=10):
        """Generate user recommendations for all items"""
        logger.info(f"Generating top {num_recommendations} users for all items")
        return self.model.recommendForAllItems(num_recommendations)
    
    def save_model(self, path):
        """Save trained model"""
        logger.info(f"Saving model to {path}")
        self.model.save(path)
    
    def load_model(self, path):
        """Load trained model"""
        logger.info(f"Loading model from {path}")
        from pyspark.ml.recommendation import ALSModel
        self.model = ALSModel.load(path)


def main():
    engine = RecommendationEngine()
    
    # Load data
    df = engine.load_data("data/ratings.csv")
    
    # Split data
    train_df, test_df = df.randomSplit([0.8, 0.2], seed=42)
    
    # Train
    engine.train_model(train_df)
    
    # Evaluate
    rmse = engine.evaluate(test_df)
    
    # Generate recommendations
    user_recs = engine.recommend_for_users(10)
    user_recs.show(5, truncate=False)
    
    # Save model
    engine.save_model("models/als_model")


if __name__ == "__main__":
    main()
