import gradio as gr
import pandas as pd
from sklearn.cluster import KMeans
import matplotlib.pyplot as plt
import seaborn as sns

def create_customer_clusters_app(n_clusters=5):
    try:
        df = pd.read_csv("Mall_Customers.csv")
    except FileNotFoundError:
        return "Error: 'Mall_Customers.csv' not found. Please upload the file."
    except Exception as e:
        return f"An error occurred while loading the CSV file: {e}"

    if df.empty:
        return "Error: DataFrame is empty after loading."

    # Select features for clustering: Annual Income (k$) and Spending Score (1-100)
    # Ensure column names are correct to avoid IndexError
    required_columns = ['Annual Income (k$)', 'Spending Score (1-100)']
    if not all(col in df.columns for col in required_columns):
        return f"Error: Missing required columns for clustering. Expected: {required_columns}. Found: {df.columns.tolist()}"

    X = df[required_columns].values

    # Perform K-Means clustering
    kmeans = KMeans(n_clusters=n_clusters, init='k-means++', n_init=10, random_state=42)
    df['Cluster'] = kmeans.fit_predict(X)

    # Plotting the clusters
    plt.figure(figsize=(10, 7))
    sns.scatterplot(
        x='Annual Income (k$)', 
        y='Spending Score (1-100)', 
        hue='Cluster', 
        data=df, 
        palette='viridis', 
        s=100, 
        alpha=0.8
    )
    plt.title(f'Customer Segments with K-Means (K={n_clusters})')
    plt.xlabel('Annual Income (k$)')
    plt.ylabel('Spending Score (1-100)')
    plt.grid(True)
    plt.legend(title='Cluster')
    
    # Save plot to a temporary file, Gradio can handle file paths
    plot_path = 'customer_clusters.png'
    plt.savefig(plot_path)
    plt.close() # Close the plot to free memory
    
    return plot_path

# Create the Gradio interface
# We'll allow the user to select the number of clusters
iface = gr.Interface(
    fn=create_customer_clusters_app,
    inputs=gr.Slider(minimum=2, maximum=10, step=1, value=5, label="Number of Clusters (K)"),
    outputs=gr.Image(label="Customer Clusters"),
    title="Mall Customer Segmentation with K-Means",
    description="Explore customer segments based on Annual Income and Spending Score. Adjust the number of clusters (K) below."
)

# Launch the Gradio app
iface.launch(debug=True, share=True)
