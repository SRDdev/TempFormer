import os
import pandas as pd


def preprocessor(data_path, buoy):
    new_data = pd.read_csv(data_path)

    max_val = float(new_data['WTMP'].max())
    new_data['WTMP'] = new_data['WTMP'] / max_val
    os.makedirs(f'data/{buoy}', exist_ok=True)
    location = f'data/{buoy}/data1.csv'
    new_data.to_csv(location, index=False)

    return max_val