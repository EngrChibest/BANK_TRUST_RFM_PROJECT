import pandas as pd
import numpy as np
import logging
import os
from sklearn.preprocessing import StandardScaler

scaler = StandardScaler()

def calculate_rfm_scores(rfm_data):

    if rfm_data is None:
        logging.info("No RFM data available for scoring")
        return None
    
    logging.info("Calculating RFM scores for segmentation")

    rfm_data['R_Score'] = pd.qcut(rfm_data['Recency'], q=5, labels=[5, 4, 3, 2, 1])
    rfm_data['F_Score'] = pd.qcut(rfm_data['Frequency'], q=5, labels=[1, 2, 3, 4, 5])
    rfm_data['M_Score'] = pd.qcut(rfm_data['Monetary'], q=5, labels=[1, 2, 3, 4, 5])

    rfm_data[['R_Score', 'F_Score', 'M_Score']] = rfm_data[['R_Score', 'F_Score', 'M_Score']].astype(int)

    rfm_data['RFM_Score'] = rfm_data['R_Score'] + rfm_data['F_Score']
    rfm_data['RFM_Group'] = (
        rfm_data['R_Score'].astype(str) 
        + rfm_data['F_Score'].astype(str) 
        + rfm_data['M_Score'].astype(str)
    )

    logging.info("RFM scoring and segmentation completed successfully.")
    logging.info(f"Average RFM Score: {rfm_data['F_Score'].mean():.2f}")

    return rfm_data
    


def prepare_for_clustering(rfm_data):
    """Preparing FRM data for Clustering"""
    if rfm_data is None:
        logging.info("No RFM data available for CLustering")
        return None
    
    logging.info("Preparing RFM data for Clustering...")

    # Extract key columns
    rfm_clustering = rfm_data[['Recency', 'Frequency', 'Monetary']].copy()

    # Log transformation to reduce skewness
    # Handle skewness with log transformation
    rfm_clustering['Recency'] = np.log1p(rfm_clustering['Recency'])
    rfm_clustering['Frequency'] = np.log1p(rfm_clustering['Frequency'])
    rfm_clustering['Monetary'] = np.log1p(rfm_clustering['Monetary'])

    # Standardize features
    rfm_scaled = scaler.fit_transform(rfm_clustering)
    rfm_scaled_df = pd.DataFrame(rfm_scaled, columns=['Recency', 'Frequency', 'Monetary'])

    logging.info("RFM Data successfully scaled and transformed for clustering")

    return rfm_scaled_df
    