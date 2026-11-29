import os
import pandas as pd


def preprocessor(data_path, buoy):
    new_data = pd.read_csv(data_path)
    max_val = float(new_data['WTMP'].max())

    for col in new_data.columns:
        if col == 'date':
            continue
        col_max = float(new_data[col].max())
        if col_max > 0:
            new_data[col] = new_data[col] / col_max

    os.makedirs(f'data/{buoy}', exist_ok=True)
    location = f'data/{buoy}/data1.csv'
    new_data.to_csv(location, index=False)

    return max_val