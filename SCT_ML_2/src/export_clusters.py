import os

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUTPUTS_PATH = os.path.join(BASE_DIR, "outputs")

def export_clustered_data(df):
    os.makedirs(OUTPUTS_PATH, exist_ok=True)
    output_path = os.path.join(OUTPUTS_PATH, "clustered_customers.csv")
    df.to_csv(output_path, index=False)
    print(f"✅ Clustered data exported to: {output_path}")

if __name__ == "__main__":
    print("Please run main.py to export clustered data.")