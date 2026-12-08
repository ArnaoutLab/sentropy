import sys
import time
import gc
import psutil
import os
from medmnist import BloodMNIST
from joblib import Parallel, delayed
import pandas as pd
from sentropy.similarity import batch_similarity
from sentropy import sentropy
import ray
from importlib.metadata import version
import numpy as np
import threading
import json


MEASURES =["alpha", "rho", "beta", "gamma", "normalized_alpha",\
"normalized_rho", "normalized_beta"]

def loading_data():
    # loading dataset
    test_dataset = BloodMNIST(split="train", download=True)

    # Extract images
    X = np.array([np.array(img) for img, label in test_dataset])[:5000, :]
    # Flatten images: (N, H, W, C) -> (N, H*W*C)
    X = X.reshape(len(X), -1).astype(np.float32)
    d = X.shape[1]

    # creating class (label) dictionary
    labels = np.array([x[0] for _, x in test_dataset])[:5000]
    label_ind = {}
    for label in set(labels):
        label_ind[label] = labels == label
    return X, label_ind, d

def rmse_sim(vec1, vec2):
    '''
    Similarity function used by sentropy (exp(-RMSE)).
    '''
    rmse = np.sqrt(np.mean((vec1 - vec2) ** 2))
    return np.exp(-rmse)

@batch_similarity
def batch_rmse(A, B):
    '''
    A version of calculating similarity in batch. 
    This function requires higher precision for input (see documentation for more details: https://sentropy.readthedocs.io/en/latest/tutorial.html#batch-similarity-functions)
    '''
    # Pairwise squared Euclidean distances
    A, B = A.astype(np.float64), B.astype(np.float64)
    sq = (
        (A * A).sum(axis=1)[:, None]
        + (B * B).sum(axis=1)[None, :]
        - 2.0 * (A @ B.T)
    )

    np.maximum(sq, 0.0, out=sq)

    # Convert RMSE into similarity
    return np.exp(-np.sqrt(sq / d))


def compute_similarity(i, j, X):
    '''
    Parallelization function
    '''
    return i, j, rmse_sim(X[i], X[j])


def get_similarity_matrix(X, n_jobs=-1):
    '''
    Parallelized calculation of similarity matrix
    '''
    n = len(X)
    similarity = np.eye(n)

    results = Parallel(n_jobs=n_jobs, return_as="generator")(
        delayed(compute_similarity)(i, j, X)
        for i in range(n)
        for j in range(i + 1, n)
    )

    for i, j, sim in results:
        similarity[i, j] = sim
        similarity[j, i] = sim

    return similarity


def block_based(X):
    '''
    calculating similarity matrix separately
    '''
    similarity = get_similarity_matrix(X, n_jobs=-1)
    return sentropy(label_ind, similarity=similarity, q=[0, 1, 1.5, np.inf], measure=MEASURES)


def row_based(X):
    '''
    row-by-row calculation
    '''
    return sentropy(label_ind, similarity=rmse_sim, sfargs=X, q=[0, 1, 1.5, np.inf], measure=MEASURES)

def batch_based(X):
    '''
    calculating with batch similarity
    '''
    return sentropy(label_ind, similarity=batch_rmse, sfargs=X, q=[0, 1, 1.5, np.inf], measure=MEASURES)


if __name__ == '__main__':

    functions = {
        "Block": block_based,
        "Row": row_based,
        "Batch": batch_based
    }

    method = sys.argv[1]
    func = functions[method]
    if method in ("row", "batch"):
        ray.init(logging_level="ERROR")

    # Load data
    X, label_ind, d = loading_data()
    

    functions = {
        "block": block_based,
        "row": row_based,
        "batch": batch_based
    }


    # Memory baseline
    gc.collect()
    process = psutil.Process(os.getpid())
    baseline = process.memory_info().rss / 1024**2
    peak = [baseline]

    # Monitor peak memory
    stop = threading.Event()

    def monitor():
        while not stop.is_set():
            peak[0] = max(peak[0], process.memory_info().rss / 1024**2)
            stop.wait(0.005)

    thread = threading.Thread(target=monitor)
    thread.start()

    # Benchmark
    start = time.perf_counter()
    result = func(X)
    elapsed = time.perf_counter() - start

    stop.set()
    thread.join()

    peak[0] = max(peak[0], process.memory_info().rss / 1024**2)

    # Output results
    with open(sys.argv[2], "w") as f:
        json.dump({
            "time_s": elapsed,
            "baseline_MiB": baseline,
            "peak_MiB": peak[0],
            "incremental_MiB": peak[0] - baseline
        }, f)

    ray.shutdown()