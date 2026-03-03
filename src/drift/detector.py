import numpy as np
import pandas as pd
from scipy import stats
import joblib
import pymysql
from datetime import datetime, timedelta
import warnings
warnings.filterwarnings('ignore')

class DriftDetector:
    def __init__(self):
        print(" Initializing Drift Detector...")
        
        # Load reference statistics from training
        self.reference_stats = joblib.load('models/reference_stats.pkl')
        self.model = joblib.load('models/churn_model.pkl')
        
        # Connect to MySQL
        self.conn = pymysql.connect(
            host='localhost',
            port=3306,
            user='admin',
            password='admin123',
            database='drift_dashboard',
            charset='utf8mb4'
        )
        print(" Connected to MySQL")
        
        # Create drift metrics table if not exists
        self.create_drift_table()
        
        # Feature list
        self.features = ['age', 'income', 'credit_score', 'account_tenure', 
                        'num_transactions', 'customer_satisfaction']
    
    def create_drift_table(self):
        """Create table for storing drift metrics"""
        with self.conn.cursor() as cursor:
            # Drop tables if they exist to recreate with correct schema
            cursor.execute('DROP TABLE IF EXISTS drift_metrics')
            cursor.execute('DROP TABLE IF EXISTS accuracy_metrics')
            
            # Create drift_metrics table - use TINYINT for boolean
            cursor.execute('''
                CREATE TABLE drift_metrics (
                    id INT AUTO_INCREMENT PRIMARY KEY,
                    date DATE,
                    feature VARCHAR(50),
                    ks_statistic FLOAT,
                    ks_pvalue FLOAT,
                    psi_score FLOAT,
                    mean_drift FLOAT,
                    drift_detected TINYINT(1),
                    severity VARCHAR(20),
                    UNIQUE KEY unique_daily_feature (date, feature)
                )
            ''')
            
            # Create accuracy_metrics table with different column names
            cursor.execute('''
                CREATE TABLE accuracy_metrics (
                    id INT AUTO_INCREMENT PRIMARY KEY,
                    date DATE UNIQUE,
                    accuracy_value FLOAT,
                    precision_value FLOAT,
                    recall_value FLOAT,
                    f1_score_value FLOAT,
                    sample_size INT
                )
            ''')
            self.conn.commit()
        print(" Drift monitoring tables created")
    
    def calculate_psi(self, expected, actual, bins=10):
        """Calculate Population Stability Index"""
        # Create bins based on expected distribution
        expected_percents, edges = np.histogram(expected, bins=bins, density=True)
        actual_percents, _ = np.histogram(actual, bins=edges, density=True)
        
        # Add small epsilon to avoid division by zero
        expected_percents = np.clip(expected_percents, 0.0001, 1)
        actual_percents = np.clip(actual_percents, 0.0001, 1)
        
        # Calculate PSI
        psi = np.sum((actual_percents - expected_percents) * 
                     np.log(actual_percents / expected_percents))
        
        return psi
    
    def detect_numerical_drift(self, feature, current_data):
        """Detect drift in numerical features"""
        # Get reference distribution parameters
        ref_mean = self.reference_stats['mean'][feature]
        ref_std = self.reference_stats['std'][feature]
        
        # Generate reference sample for comparison
        np.random.seed(42)
        reference_sample = np.random.normal(ref_mean, ref_std, size=len(current_data))
        
        # KS Test
        ks_stat, ks_pvalue = stats.ks_2samp(reference_sample, current_data)
        
        # PSI calculation
        psi_score = self.calculate_psi(reference_sample, current_data)
        
        # Mean drift (in standard deviations)
        mean_drift = abs(current_data.mean() - ref_mean) / ref_std
        
        # Determine if drift detected
        drift_detected = ks_pvalue < 0.05 or psi_score > 0.1
        
        # Determine severity
        if psi_score > 0.25:
            severity = 'HIGH'
        elif psi_score > 0.1:
            severity = 'MEDIUM'
        else:
            severity = 'LOW'
        
        return {
            'feature': feature,
            'ks_statistic': ks_stat,
            'ks_pvalue': ks_pvalue,
            'psi_score': psi_score,
            'mean_drift': mean_drift,
            'drift_detected': drift_detected,
            'severity': severity
        }
    
    def load_todays_data(self):
        """Load today's predictions from MySQL"""
        today = datetime.now().date()
        
        query = '''
            SELECT * FROM predictions 
            WHERE DATE(timestamp) = %s
        '''
        
        df = pd.read_sql(query, self.conn, params=[today])
        return df
    
    def calculate_accuracy(self):
        """Calculate model accuracy using actual values"""
        query = '''
            SELECT p.*, a.actual 
            FROM predictions p
            JOIN actuals a ON p.record_id = a.record_id
            WHERE DATE(a.timestamp) = CURDATE()
        '''
        
        df = pd.read_sql(query, self.conn)
        
        if len(df) == 0:
            return None
        
        # Calculate metrics
        from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
        
        accuracy = accuracy_score(df['actual'], df['prediction'])
        
        try:
            precision = precision_score(df['actual'], df['prediction'])
            recall = recall_score(df['actual'], df['prediction'])
            f1 = f1_score(df['actual'], df['prediction'])
        except:
            precision = recall = f1 = 0
        
        return {
            'date': datetime.now().date(),
            'accuracy': accuracy,
            'precision': precision,
            'recall': recall,
            'f1_score': f1,
            'sample_size': len(df)
        }
    
    def run_daily_drift_detection(self):
        """Run drift detection on today's data"""
        print(f"\n Running drift detection for {datetime.now().date()}...")
        
        # Load today's data
        df = self.load_todays_data()
        
        if len(df) == 0:
            print(" No data found for today")
            print(" Run the simulator and consumer first to generate data")
            return None, None
        
        print(f" Loaded {len(df)} records for analysis")
        
        # Detect drift for each feature
        drift_results = []
        for feature in self.features:
            if feature in df.columns:
                result = self.detect_numerical_drift(feature, df[feature])
                drift_results.append(result)
                
                # Print result
                status = "🔴 DRIFT" if result['drift_detected'] else "🟢 STABLE"
                print(f"{status} - {feature}: PSI={result['psi_score']:.3f}, "
                      f"p-value={result['ks_pvalue']:.3f} ({result['severity']})")
        
        # Save to database
        self.save_drift_results(drift_results)
        
        # Calculate and save accuracy
        accuracy = self.calculate_accuracy()
        if accuracy:
            self.save_accuracy(accuracy)
            print(f" Model Accuracy: {accuracy['accuracy']:.2%} "
                  f"(based on {accuracy['sample_size']} samples)")
        
        return drift_results, accuracy
    
    def save_drift_results(self, results):
        """Save drift results to MySQL - convert boolean to int"""
        today = datetime.now().date()
        
        with self.conn.cursor() as cursor:
            for r in results:
                # Convert boolean to integer (1 for True, 0 for False)
                drift_detected_int = 1 if r['drift_detected'] else 0
                
                cursor.execute('''
                    INSERT INTO drift_metrics 
                    (date, feature, ks_statistic, ks_pvalue, psi_score, 
                     mean_drift, drift_detected, severity)
                    VALUES (%s, %s, %s, %s, %s, %s, %s, %s)
                    ON DUPLICATE KEY UPDATE
                        ks_statistic = VALUES(ks_statistic),
                        ks_pvalue = VALUES(ks_pvalue),
                        psi_score = VALUES(psi_score),
                        mean_drift = VALUES(mean_drift),
                        drift_detected = VALUES(drift_detected),
                        severity = VALUES(severity)
                ''', (
                    today, r['feature'], float(r['ks_statistic']), float(r['ks_pvalue']),
                    float(r['psi_score']), float(r['mean_drift']), drift_detected_int, 
                    r['severity']
                ))
            self.conn.commit()
        print(f" Saved {len(results)} drift results to database")
    
    def save_accuracy(self, accuracy):
        """Save accuracy metrics to MySQL"""
        with self.conn.cursor() as cursor:
            cursor.execute('''
                INSERT INTO accuracy_metrics 
                (date, accuracy_value, precision_value, recall_value, f1_score_value, sample_size)
                VALUES (%s, %s, %s, %s, %s, %s)
                ON DUPLICATE KEY UPDATE
                    accuracy_value = VALUES(accuracy_value),
                    precision_value = VALUES(precision_value),
                    recall_value = VALUES(recall_value),
                    f1_score_value = VALUES(f1_score_value),
                    sample_size = VALUES(sample_size)
            ''', (
                accuracy['date'], float(accuracy['accuracy']), 
                float(accuracy['precision']), float(accuracy['recall']),
                float(accuracy['f1_score']), accuracy['sample_size']
            ))
            self.conn.commit()
        print(f" Saved accuracy metrics to database")
    
    def close(self):
        """Close database connection"""
        self.conn.close()

if __name__ == "__main__":
    detector = DriftDetector()
    results, accuracy = detector.run_daily_drift_detection()
    detector.close()
