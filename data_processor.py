import pandas as pd
import numpy as np
import logging
import os

# configure logging for background execution
logging.basicConfig(
    level=logging.INFO,
    format= "%(asctime)s [%(levelname)s] %(message)s"
)

def fetch_data(csv_file_path):
    """Fetch data from csv file"""
    try:
        # check if file exists
        if not os.path.exists(csv_file_path):
            logging.error(f" CSV file not found: {csv_file_path}")
            return None
        
        #Read csv file
        data = pd.read_csv(csv_file_path)
        logging.info(f"Successfully loaded {len(data)} transactions from {csv_file_path}.")
        return data
    except Exception as e:
        logging.error("Error loading data from csv: {str(e)}")
        return None
    

def preprocess_data(data):
    """Preprocess the ransaction data with consistency checks."""
    if data is None:
        logging.error("No data available. Please fetch data first.")
        return None
    logging.info(" Starting Data Preprocessing....")
    df = data.copy()

    # Check for duplicates
    logging.info("Checking for duplicates...")
    total_duplicates = df.duplicated().sum()
    transaction_duplicates = df['TransactionID'].duplicated().sum()
    logging.info(f"Duplicate Transactions: {total_duplicates}")
    logging.info(f"Duplicate transactionsIDs: {transaction_duplicates}")

    # Dropping duplicated transaction id
    df = df.drop_duplicates(subset=['TransactionID'])

    # Data consistency checks
    logging.info("Checking data consistency...")
    unique_customers = df['CustomerID'].nunique()
    logging.info(f"Unique customers: {unique_customers}")
    # Handling Missing Data
    df = df.dropna()

    # Checking for invalid dates
    logging.info("Checking date range...")
    df['CustomerDOB'] = pd.to_datetime(df['CustomerDOB'], errors='coerce') 

    # Ensure proper datetime format
    df['TransactionDate'] = pd.to_datetime(df['TransactionDate'], errors='coerce')
    return df 



def calculate_rfm_metrics(data):
    """Calculate RFM metrics"""
    if data is None:
        logging.info(f"No data available, please fetch and prepare data first ")
        return None
    
    logging.info(f"Calculating RFM metrics...")

    reference_date = data['TransactionDate'].max() + pd.Timedelta(days=1)

    # Calculate RFM metrics for each customer
    rfm_df = data.groupby('CustomerID').agg({
    'TransactionDate': lambda x: (reference_date - x.max()).days,   # Recency
    'TransactionID': 'count',                                       # Frequency
    'TransactionAmount': 'sum'                                      # Monetary
    }).reset_index()

    rfm_df.columns = ['CustomerID', 'Recency', 'Frequency', 'Monetary']

    # Add customer demographics to RFM data
    customer_demographics = data.groupby('CustomerID').agg({
    'CustomerDOB': 'first',
    'CustGender': 'first',
    'CustLocation': 'first',
    'CustAccountBalance': 'last'
    }).reset_index()

    rfm_df = rfm_df.merge(customer_demographics, on='CustomerID', how='left')
    return rfm_df