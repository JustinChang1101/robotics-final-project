from collections import deque
import numpy as np

class LatencyTraker:
    def __init__(self):
        self.latencies = deque(maxlen=100)

    def add_latency(self, latency):
        self.latencies.append(latency)

    def get_average_latency(self):
        return np.mean(self.latencies) if self.latencies else 0.0

    def get_percentile_latency(self, percentile):
        return np.percentile(self.latencies, percentile) if self.latencies else 0.0