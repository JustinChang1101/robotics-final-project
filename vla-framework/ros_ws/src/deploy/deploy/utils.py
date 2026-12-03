from collections import deque

class FPSCounter:
    def __init__(self, window_size=5):
        self.window_size = window_size
        self.timestamps = deque(maxlen=window_size)
    def update(self, timestamp):
        self.timestamps.append(timestamp)
    def get_fps(self):
        if len(self.timestamps) < 2:
            return 0.0
        time_diff = self.timestamps[-1] - self.timestamps[0]
        if time_diff == 0:
            return float('inf')
        return (len(self.timestamps) - 1) / time_diff
