import pickle
import os

# Save/load helpers
def save_to_pkl(data, filename):
    with open(filename, "wb") as f:
        pickle.dump(data, f)

def load_from_pkl(filename):
    if os.path.exists(filename):
        with open(filename, "rb") as f:
            return pickle.load(f)
    return None
