from kafka import KafkaConsumer
import json
import time
from datetime import datetime
import pymysql
from pymysql.cursors import DictCursor
import sys

class PredictionLogger:
    def __init__(self):
        print(" Initializing Prediction Logger...")
        
        # Connect to Kafka
        self.connect_to_kafka()
        
        # Initialize MySQL connection
        self.init_database()
        self.processed_ids = set()
        
    def connect_to_kafka(self):
        """Connect to Kafka with proper configuration"""
        try:
            print(" Connecting to Kafka...")
            
            # Consumer for predictions
            self.consumer = KafkaConsumer(
                'prediction-logs',
                bootstrap_servers=['localhost:9092'],
                value_deserializer=lambda x: json.loads(x.decode('utf-8')),
                auto_offset_reset='earliest',
                group_id='prediction-logger-group',
                enable_auto_commit=True,
                consumer_timeout_ms=1000
            )
            
            # Consumer for actual values
            self.actual_consumer = KafkaConsumer(
                'actual-values',
                bootstrap_servers=['localhost:9092'],
                value_deserializer=lambda x: json.loads(x.decode('utf-8')),
                auto_offset_reset='earliest',
                group_id='actual-logger-group',
                enable_auto_commit=True,
                consumer_timeout_ms=1000
            )
            
            print(" Kafka consumers connected successfully!")
            
        except Exception as e:
            print(f" Failed to connect to Kafka: {e}")
            print(" Make sure Kafka is running: docker ps | grep kafka")
            sys.exit(1)
    
    def init_database(self):
        """Initialize MySQL database and tables"""
        try:
            print(" Connecting to MySQL...")
            self.conn = pymysql.connect(
                host='localhost',
                port=3306,
                user='admin',
                password='admin123',
                database='drift_dashboard',
                charset='utf8mb4',
                cursorclass=pymysql.cursors.DictCursor
            )
            
            # Drop and recreate tables to fix primary key issue
            with self.conn.cursor() as cursor:
                cursor.execute('DROP TABLE IF EXISTS predictions')
                cursor.execute('DROP TABLE IF EXISTS actuals')
                
                # Create predictions table with AUTO_INCREMENT
                cursor.execute('''
                    CREATE TABLE predictions (
                        id INT AUTO_INCREMENT PRIMARY KEY,
                        record_id INT,
                        age FLOAT,
                        income FLOAT,
                        credit_score FLOAT,
                        account_tenure FLOAT,
                        num_transactions INT,
                        customer_satisfaction FLOAT,
                        prediction INT,
                        prediction_proba FLOAT,
                        model_version VARCHAR(10),
                        timestamp DATETIME,
                        UNIQUE KEY unique_record (record_id)
                    )
                ''')
                
                # Create actuals table
                cursor.execute('''
                    CREATE TABLE actuals (
                        id INT AUTO_INCREMENT PRIMARY KEY,
                        record_id INT UNIQUE,
                        actual INT,
                        timestamp DATETIME
                    )
                ''')
                
                self.conn.commit()
            print(" MySQL connected and tables initialized")
        except Exception as e:
            print(f" Database connection failed: {e}")
            print(" Make sure MySQL is running: docker ps | grep mysql")
            self.conn = None
    
    def save_prediction(self, record):
        """Save prediction record to MySQL"""
        if not self.conn:
            return
        
        # Skip if already processed
        if record['record_id'] in self.processed_ids:
            print(f"⏭ Skipping duplicate record {record['record_id']}")
            return
        
        try:
            with self.conn.cursor() as cursor:
                sql = '''
                    INSERT INTO predictions 
                    (record_id, age, income, credit_score, account_tenure, 
                     num_transactions, customer_satisfaction, prediction, 
                     prediction_proba, model_version, timestamp)
                    VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
                    ON DUPLICATE KEY UPDATE
                        prediction = VALUES(prediction),
                        timestamp = VALUES(timestamp)
                '''
                features = record['features']
                cursor.execute(sql, (
                    record['record_id'],
                    features['age'],
                    features['income'],
                    features['credit_score'],
                    features['account_tenure'],
                    features['num_transactions'],
                    features['customer_satisfaction'],
                    record['prediction'],
                    record['prediction_proba'],
                    record['model_version'],
                    record['timestamp']
                ))
                self.conn.commit()
                self.processed_ids.add(record['record_id'])
                print(f" Saved prediction {record['record_id']} to database")
        except Exception as e:
            print(f" Failed to save prediction: {e}")
    
    def save_actual(self, record):
        """Save actual value record to MySQL"""
        if not self.conn:
            return
        
        try:
            with self.conn.cursor() as cursor:
                sql = '''
                    INSERT INTO actuals (record_id, actual, timestamp)
                    VALUES (%s, %s, %s)
                    ON DUPLICATE KEY UPDATE
                        actual = VALUES(actual),
                        timestamp = VALUES(timestamp)
                '''
                cursor.execute(sql, (
                    record['record_id'],
                    record['actual'],
                    record['timestamp']
                ))
                self.conn.commit()
                print(f" Saved actual {record['record_id']} to database")
        except Exception as e:
            print(f" Failed to save actual: {e}")
    
    def run(self):
        """Run both consumers"""
        print("\n Listening for messages... (Press Ctrl+C to stop)")
        print("-" * 50)
        
        try:
            # Process messages from both topics
            while True:
                # Check for prediction messages
                pred_records = self.consumer.poll(timeout_ms=1000, max_records=10)
                for topic_partition, messages in pred_records.items():
                    for message in messages:
                        print(f" Received prediction: {message.value['record_id']}")
                        self.save_prediction(message.value)
                
                # Check for actual value messages
                actual_records = self.actual_consumer.poll(timeout_ms=1000, max_records=10)
                for topic_partition, messages in actual_records.items():
                    for message in messages:
                        print(f" Received actual: {message.value['record_id']}")
                        self.save_actual(message.value)
                
                time.sleep(0.1)
                        
        except KeyboardInterrupt:
            print("\n\n🛑 Logger stopped by user")
        finally:
            if self.consumer:
                self.consumer.close()
            if self.actual_consumer:
                self.actual_consumer.close()
            if self.conn:
                self.conn.close()

if __name__ == "__main__":
    logger = PredictionLogger()
    logger.run()
