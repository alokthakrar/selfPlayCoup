import random
import torch
from typing import List, Tuple

class ReservoirBuffer:
    def __init__(self, capacity: int):
        self.capacity = capacity
        self.buffer = []
        self.seen_so_far = 0

    def add(self, item):
        if len(self.buffer) < self.capacity:
            self.buffer.append(item)
        else:
            # Reservoir sampling
            j = random.randint(0, self.seen_so_far)
            if j < self.capacity:
                self.buffer[j] = item
        self.seen_so_far += 1

    def sample(self, batch_size: int):
        return random.sample(self.buffer, min(len(self.buffer), batch_size))

    def __len__(self):
        return len(self.buffer)
