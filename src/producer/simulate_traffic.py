import json
import time
import random
import numpy as np
import pandas as pd
from kafka import KafkaProducer
import joblib
from datetime import datetime
import os
import sys

# Add parent directory to path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

class DataSimulator:
    def __init__(self):
        print(" Initializing Data Simulator...")
        
        # Initialize Kafka producer
        self.producer = KafkaProducer(
            bootstrap_servers=['localhost:9092'],
            value_serializer=lambda x: json.dumps(x).encode('utf-8')
        )
        print(" Kafka producer connected")
        
        # Load model and reference stats
        try:
            self.model = joblib.load('models/churn_model.pkl')
            self.reference_stats = joblib.load('models/reference_stats.pkl')
            print(" Model and reference stats loaded")
        except FileNotFoundError:
            print(" Model files not found. Please run train.py first")
            sys.exit(1)
        
        self.record_count = 0
        
    def generate_record(self, drift_intensity=0.0):
        """Generate a single prediction record with optional drift"""
        
        # Base distribution (from training)
        record = {
            'age': np.random.normal(45, 15),
            'income': np.random.normal(60000, 20000),
            'credit_score': np.random.normal(700, 50),
            'account_tenure': np.random.exponential(5),
            'num_transactions': np.random.poisson(20),
            'customer_satisfaction': np.random.uniform(1, 5),
        }
        
        # Introduce drift if specified
        if drift_intensity > 0:
            # Age drift (customer base getting younger)
            record['age'] -= drift_intensity * np.random.normal(5, 2)
            
            # Income drift (economic changes - income increasing)
            record['income'] += drift_intensity * np.random.normal(10000, 5000)
            
            # Credit score drift (stricter lending - scores increasing)
            record['credit_score'] += drift_intensity * np.random.normal(20, 10)
            
            # Transaction drift (more digital transactions)
            record['num_transactions'] += drift_intensity * np.random.poisson(5)
        
        # Ensure non-negative values
        record['age'] = max(18, record['age'])
        record['income'] = max(0, record['income'])
        record['credit_score'] = max(300, min(850, record['credit_score']))
        record['account_tenure'] = max(0, record['account_tenure'])
        record['num_transactions'] = max(0, int(record['num_transactions']))
        record['customer_satisfaction'] = max(1, min(5, record['customer_satisfaction']))
        
        # Get prediction
        features = pd.DataFrame([record])
        prediction = int(self.model.predict(features)[0])
        prediction_proba = float(self.model.predict_proba(features)[0].max())
        
        return {
            'features': record,
            'prediction': prediction,
            'prediction_proba': round(prediction_proba, 4),
            'model_version': 'v1.0',
            'timestamp': datetime.now().isoformat(),
            'record_id': self.record_count
        }
    
    def simulate_actual_value(self, prediction_record):
        """Simulate actual value arriving later (for accuracy tracking)"""
        # 90% of predictions are correct, 10% are wrong
        if random.random() < 0.9:
            actual = prediction_record['prediction']
        else:
            actual = 1 - prediction_record['prediction']
        
        return {
            'record_id': prediction_record['record_id'],
            'actual': actual,
            'timestamp': datetime.now().isoformat()
        }
    
    def run(self, duration_minutes=5, records_per_second=2):
        """Run simulator for specified duration"""
        print(f"\n Starting data simulation for {duration_minutes} minutes...")
        print(f" Sending {records_per_second} records per second")
        print("-" * 50)
        
        start_time = time.time()
        end_time = start_time + (duration_minutes * 60)
        
        # Gradually increase drift over time
        while time.time() < end_time:
            elapsed = (time.time() - start_time) / 60  # minutes
            # Max drift after 3 minutes
            drift_intensity = min(elapsed / 3, 1.0)
            
            # Generate and send record
            record = self.generate_record(drift_intensity)
            self.producer.send('prediction-logs', value=record)
            self.record_count += 1
            
            # Also send actual value (simulating delay)
            if self.record_count % 5 == 0:  # Every 5th record gets actual value
                actual_record = self.simulate_actual_value(record)
                self.producer.send('actual-values', value=actual_record)
            
            # Print progress every 10 records
            if self.record_count % 10 == 0:
                print(f" Sent {self.record_count} records | Drift: {drift_intensity:.2f} | "
                      f"Sample - Age: {record['features']['age']:.0f}, "
                      f"Pred: {record['prediction']}")
            
            time.sleep(1 / records_per_second)
        
        print("-" * 50)
        print(f" Simulation complete! Sent {self.record_count} records.")
        self.producer.flush()
        self.producer.close()

if __name__ == "__main__":
    simulator = DataSimulator()
    
    # Get user input for duration
    try:
        minutes = int(input("Enter simulation duration in minutes (default 5): ") or "5")
        simulator.run(duration_minutes=minutes)
    except KeyboardInterrupt:
        print("\n\n🛑 Simulation stopped by user")
        simulator.producer.flush()
        simulator.producer.close()
    except Exception as e:
        print(f" Error: {e}")
