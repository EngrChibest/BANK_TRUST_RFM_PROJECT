import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
import numpy as np

# Initialize visual style
plt.style.use('seaborn-v0_8')
sns.set_palette("husl")

def generate_cluster_profiles(rfm_df):
    """Generate Summarised cluster profiles from RFM data"""
    cluster_profiles = rfm_df.groupby('Cluster_Name').agg({
        'Recency': ['mean', 'std'],
        'Frequency': ['mean', 'std'],
        'Monetary': ['mean', 'std'],
        'CustomerID': 'count',
        'CustAccountBalance': 'mean'
    }).round(2)

    # flatten columns
    cluster_profiles.columns = ['_'.join(col).strip() for col in cluster_profiles.columns.values]
    cluster_profiles = cluster_profiles.rename(columns={
        'Recency_mean': 'AVE_Recency',
        'Recency_std': 'STD_Recency',
        'Frequency_mean': 'AVE_Frequency',
        'Frequency_std': 'STD_Frequency',
        'Monetary_mean': 'AVE_Monetary',
        'Monetary_std': 'STD_Monetary',
        'CustomerID_count': 'Customer_Count',
        'CustAccountBalance_mean': 'AVE_Account_Balance'
    })
    cluster_profiles['Percentage'] = (cluster_profiles['Customer_Count'] / len(rfm_df)* 100).round(2)
    return cluster_profiles


def plot_segmentation_distribution(rfm_df):
    """Generaate a pie chart of customer segmentation distribution"""
    # === Big Pie chart for customer distribution ===
    segment_counts = rfm_df['Cluster_Name'].value_counts()
    colors = ['#FF686B', '#4ECDCA', '#45B7D1', '#96CEBA', '#FFEAA7', 'DDA0DD', '#98D8C8']
    explode = [0.05] * len(segment_counts)

    fig, ax = plt.subplots(figsize=(12, 8))
    wedges, texts, autotexts = ax.pie(
        segment_counts.values,
        labels=segment_counts.index,
        autopct=lambda p: f'{p:.1f}%\n({int(p * sum(segment_counts.values) / 100):,})',
        startangle=90,
        colors=colors[:len(segment_counts)],
        explode=explode,
        shadow=True
    )

    for autotext in autotexts:
        autotext.set_color('white')
        autotext.set_fontweight('bold')

    plt.title('RFM Customer Distribution by Segment\n', fontsize=16, fontweight='bold')
    plt.axis('equal')
    return fig


def plot_rfm_comparison(cluster_profiles):
    """Generate a bar chart comparing RFM matrics across segments"""
    rfm_metrics = ['AVE_Recency', 'AVE_Frequency', 'AVE_Monetary']
    x_pos = np.arange(len(cluster_profiles)) # Number of customer segments
    width = 0.25  # Width of each individual bar within a group

    fig, ax = plt.subplots(figsize=(12, 7))
    for i, metric in enumerate(rfm_metrics):
        values = cluster_profiles[metric].values
        if metric == 'AVE_Monetary':
            values = values / 1000 # thousand
        ax.bar(x_pos, values, width, label=metric.replace('AVE_', ''), alpha=0.8)
        

    ax.set_xlabel('Customer Segment')
    ax.set_ylabel('Value (Monetary in thousands)')
    ax.set_title('Average RFM Values by Segment')
    ax.set_xticks(x_pos + width)
    ax.set_xticklabels(cluster_profiles.index, rotation=45, ha='right') # Set ticks at group centers
    ax.legend()
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    return fig


def plot_segment_sizes(cluster_profiles):
    """Generate horizontal bar chart comparing segment sizes"""
    colors = ['#FF686B', '#4ECDCA', '#45B7D1', '#96CEBA', '#FFEAA7', 'DDA0DD', '#98D8C8']
    segment_sizes = cluster_profiles.sort_values('Customer_Count')['Customer_Count']

    fig, ax =plt.subplots(figsize=(10, 6))
    bars = ax.barh(range(len(segment_sizes)), segment_sizes.values, color=colors[:len(segment_sizes)])
    ax.set_yticks(range(len(segment_sizes)))
    ax.set_yticklabels(segment_sizes.index)
    ax.set_xlabel('Number of Customers')
    ax.set_ylabel('Customer Segment')
    plt.title('Segment Size Comparison')
    for i, v in enumerate(segment_sizes.values):
        plt.text(v + 100, i, f'{v:,}', va='center', fontweight='bold')
    plt.tight_layout()
    return fig


def plot_segment_revenue_percentage(rfm_df):
    """Generate a donut chart revenue contribution (%) of each segment with percentage ;abels"""
    # Calculate revenue contribution per segment
    revenue_per_segment = rfm_df.groupby('Cluster_Name')['Monetary'].sum()
    total_revenue = revenue_per_segment.sum()
    revenue_pct = (revenue_per_segment / total_revenue * 100).round(2).sort_values(ascending=False)
    
    colors = ['#FF686B', '#4ECDCA', '#45B7D1', '#96CEBA', '#FFEAA7', 'DDA0DD', '#98D8C8']

    fig, ax = plt.subplots(figsize=(8, 8))
    wedges, texts = ax.pie(
        revenue_pct.values,
        labels=[f"{v}%" for v in revenue_pct.values],
        colors=colors[:len(revenue_pct)],
        startangle = 90,
        wedgeprops=dict(width=0.4),
    )


    #
    for text in texts:
        text.set_fontsize(9)
        text.set_fontweight('bold')
        text.set_rotation(90)

    
    ax.legend(
        wedges,
        revenue_pct.index,
        title="Customer Segments",
        loc="center left",
        bbox_to_anchor=(1, 0, 0.5, 1)
    )

    ax.set_title("Revenue Contribution by Customer Segment", fontsize=14, fontweight='bold')
    plt.tight_layout()
    return fig