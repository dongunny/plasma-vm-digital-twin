import pandas as pd
import numpy as np
import os
import matplotlib.pyplot as plt
import seaborn as sns
import plotly.express as px
import plotly.graph_objects as go

def run_eda(data_dir='data/raw', output_dir='eda_outputs'):
    os.makedirs(output_dir, exist_ok=True)
    
    # 1. Load data
    print("Loading data...")
    files = [f for f in os.listdir(data_dir) if f.endswith('.csv')]
    dfs = []
    for f in files:
        df = pd.read_csv(os.path.join(data_dir, f))
        df['File'] = f
        dfs.append(df)
    
    full_df = pd.concat(dfs, ignore_index=True)
    print(f"Total Rows: {len(full_df)}")
    print(f"Sensors: {list(full_df.columns)}")
    
    # 2. EDA: Sensor Distribution by Fault Label
    print("Generating Sensor Distributions...")
    # Select a few key sensors for visualization
    key_sensors = ['Chamber_Pressure', 'Coolant_Flow', 'Wafer_Temperature', 'Ion_Voltage']
    
    plt.figure(figsize=(15, 10))
    for i, sensor in enumerate(key_sensors, 1):
        plt.subplot(2, 2, i)
        sns.boxplot(data=full_df, x='Fault_Label', y=sensor, palette='Set2')
        plt.title(f'Distribution of {sensor} by Fault Status')
    
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'sensor_distributions.png'), dpi=150)
    plt.close()
    
    # 3. EDA: Time-series of a specific fault file
    print("Generating Time-Series Plots...")
    fault_files = full_df[full_df['Fault_Label'] == 1]['File'].unique()
    if len(fault_files) > 0:
        example_fault = full_df[full_df['File'] == fault_files[0]].copy()
        
        # Plotly Interactive HTML
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=example_fault['Time'], y=example_fault['Coolant_Flow'], name='Coolant Flow', line=dict(color='blue')))
        fig.add_trace(go.Scatter(x=example_fault['Time'], y=example_fault['Wafer_Temperature']/10, name='Wafer Temp (Scaled)', line=dict(color='red')))
        fig.add_trace(go.Scatter(x=example_fault['Time'], y=example_fault['Recipe_Step']*5, name='Recipe Step (Scaled)', line=dict(color='green', dash='dot')))
        
        fig.update_layout(title=f'Time Series showing Fault Inception (File: {fault_files[0]})',
                          xaxis_title='Time Step', yaxis_title='Sensor Value')
        fig.write_html(os.path.join(output_dir, 'fault_timeseries_interactive.html'))
        
        # Also save static image
        plt.figure(figsize=(12, 5))
        plt.plot(example_fault['Time'], example_fault['Coolant_Flow'], label='Coolant Flow', color='blue')
        plt.plot(example_fault['Time'], example_fault['Wafer_Temperature']/10, label='Wafer Temp (Scaled)', color='red')
        plt.axvline(x=600, color='black', linestyle='--', label='Fault Injection Start')
        plt.title(f'Time Series of Fault Run ({fault_files[0]})')
        plt.legend()
        plt.savefig(os.path.join(output_dir, 'fault_timeseries_static.png'), dpi=150)
        plt.close()

    print(f"EDA successfully completed. Check outputs in '{output_dir}'.")

if __name__ == '__main__':
    run_eda()
