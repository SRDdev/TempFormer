#-------------Imports-----------#
from typing import List
import numpy as np
import pandas as pd
from pandas.tseries import offsets
from pandas.tseries.frequencies import to_offset

#----------------Time Features------------#
class TimeFeature:
    def __init__(self):
        """Base class for time feature extraction."""
        pass

    def __call__(self, index: pd.DatetimeIndex) -> np.ndarray:
        """
        Extract time features from the given DatetimeIndex.

        Args:
        - index (pd.DatetimeIndex): DatetimeIndex.

        Returns:
        - np.ndarray: Extracted time features.
        """
        pass

    def __repr__(self):
        """
        Return a string representation of the TimeFeature instance.

        Returns:
        - str: String representation.
        """
        return self.__class__.__name__ + "()"

class SecondOfMinute(TimeFeature):
    """Minute of hour encoded as value between [-0.5, 0.5]"""
    def __call__(self, index: pd.DatetimeIndex) -> np.ndarray:
        """
        Extract second of minute feature.

        Args:
        - index (pd.DatetimeIndex): DatetimeIndex.

        Returns:
        - np.ndarray: Extracted second of minute feature.
        """
        return index.second / 59.0 - 0.5

class MinuteOfHour(TimeFeature):
    """Minute of hour encoded as value between [-0.5, 0.5]"""
    def __call__(self, index: pd.DatetimeIndex) -> np.ndarray:
        """
        Extract minute of hour feature.

        Args:
        - index (pd.DatetimeIndex): DatetimeIndex.

        Returns:
        - np.ndarray: Extracted minute of hour feature.
        """
        return index.minute / 59.0 - 0.5

class HourOfDay(TimeFeature):
    """Hour of day encoded as value between [-0.5, 0.5]"""
    def __call__(self, index: pd.DatetimeIndex) -> np.ndarray:
        """
        Extract hour of day feature.

        Args:
        - index (pd.DatetimeIndex): DatetimeIndex.

        Returns:
        - np.ndarray: Extracted hour of day feature.
        """
        return index.hour / 23.0 - 0.5

class DayOfWeek(TimeFeature):
    """Day of week encoded as value between [-0.5, 0.5]"""
    def __call__(self, index: pd.DatetimeIndex) -> np.ndarray:
        """
        Extract day of week feature.

        Args:
        - index (pd.DatetimeIndex): DatetimeIndex.

        Returns:
        - np.ndarray: Extracted day of week feature.
        """
        return index.dayofweek / 6.0 - 0.5

class DayOfMonth(TimeFeature):
    """Day of month encoded as value between [-0.5, 0.5]"""
    def __call__(self, index: pd.DatetimeIndex) -> np.ndarray:
        """
        Extract day of month feature.

        Args:
        - index (pd.DatetimeIndex): DatetimeIndex.

        Returns:
        - np.ndarray: Extracted day of month feature.
        """
        return (index.day - 1) / 30.0 - 0.5

class DayOfYear(TimeFeature):
    """Day of year encoded as value between [-0.5, 0.5]"""
    def __call__(self, index: pd.DatetimeIndex) -> np.ndarray:
        """
        Extract day of year feature.

        Args:
        - index (pd.DatetimeIndex): DatetimeIndex.

        Returns:
        - np.ndarray: Extracted day of year feature.
        """
        return (index.dayofyear - 1) / 365.0 - 0.5

class MonthOfYear(TimeFeature):
    """Month of year encoded as value between [-0.5, 0.5]"""
    def __call__(self, index: pd.DatetimeIndex) -> np.ndarray:
        """
        Extract month of year feature.

        Args:
        - index (pd.DatetimeIndex): DatetimeIndex.

        Returns:
        - np.ndarray: Extracted month of year feature.
        """
        return (index.month - 1) / 11.0 - 0.5

class WeekOfYear(TimeFeature):
    """Week of year encoded as value between [-0.5, 0.5]"""
    def __call__(self, index: pd.DatetimeIndex) -> np.ndarray:
        """
        Extract week of year feature.

        Args:
        - index (pd.DatetimeIndex): DatetimeIndex.

        Returns:
        - np.ndarray: Extracted week of year feature.
        """
        return (index.isocalendar().week.to_numpy() - 1) / 52.0 - 0.5

def time_features_from_frequency_str(freq_str: str) -> List[TimeFeature]:
    """
    Returns a list of time features that will be appropriate for the given frequency string.

    Args:
    - freq_str (str): Frequency string of the form [multiple][granularity] such as "12H", "5min", "1D" etc.

    Returns:
    - List[TimeFeature]: List of time features.
    """
    features_by_offsets = {
        offsets.YearEnd: [],
        offsets.QuarterEnd: [MonthOfYear],
        offsets.MonthEnd: [MonthOfYear],
        offsets.Week: [DayOfMonth, WeekOfYear],
        offsets.Day: [DayOfWeek, DayOfMonth, DayOfYear],
        offsets.BusinessDay: [DayOfWeek, DayOfMonth, DayOfYear],
        offsets.Hour: [HourOfDay, DayOfWeek, DayOfMonth, DayOfYear],
        offsets.Minute: [
            MinuteOfHour,
            HourOfDay,
            DayOfWeek,
            DayOfMonth,
            DayOfYear,
        ],
        offsets.Second: [
            SecondOfMinute,
            MinuteOfHour,
            HourOfDay,
            DayOfWeek,
            DayOfMonth,
            DayOfYear,
        ],
    }

    offset = to_offset(freq_str)

    for offset_type, feature_classes in features_by_offsets.items():
        if isinstance(offset, offset_type):
            return [cls() for cls in feature_classes]

    supported_freq_msg = f"""
    Unsupported frequency {freq_str}
    The following frequencies are supported:
        Y   - yearly
            alias: A
        M   - monthly
        W   - weekly
        D   - daily
        B   - business days
        H   - hourly
        T   - minutely
            alias: min
        S   - secondly
    """
    raise RuntimeError(supported_freq_msg)

def time_features(dates, timeenc=1, freq='h'):
    """
    Extract time features from the given dates dataframe.

    Args:
    - dates: DataFrame with a 'date' column.
    - timeenc (int): Time encoding parameter. Default is 1.
    - freq (str): The frequency of the time series data. Default is 'h'.

    Returns:
    - np.ndarray: Extracted time features.
    """
    if timeenc == 0:
        dates['month'] = dates.date.apply(lambda row: row.month, 1)
        dates['day'] = dates.date.apply(lambda row: row.day, 1)
        dates['weekday'] = dates.date.apply(lambda row: row.weekday(), 1)
        dates['hour'] = dates.date.apply(lambda row: row.hour, 1)
        dates['minute'] = dates.date.apply(lambda row: row.minute, 1)
        dates['minute'] = dates.minute.map(lambda x: x // 15)
        freq_map = {
            'y': [], 'm': ['month'], 'w': ['month'], 'd': ['month', 'day', 'weekday'],
            'b': ['month', 'day', 'weekday'], 'h': ['month', 'day', 'weekday', 'hour'],
            't': ['month', 'day', 'weekday', 'hour', 'minute'],
        }
        return dates[freq_map[freq.lower()]].values
    if timeenc == 1:
        dates = pd.to_datetime(dates.date.values)
        return np.vstack([feat(dates) for feat in time_features_from_frequency_str(freq)]).transpose(1, 0)
