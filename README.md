# Project-1
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt


# LOAD DATASET

df = pd.read_csv("rul_hrs.csv")

# use first 10000 rows
df = df.iloc[:10000]

print("Dataset shape:", df.shape)


# RUL → 4 CATEGORY TRANSFORMATION

rul = df["rul"].values

Q10 = np.quantile(rul, 0.10)
Q50 = np.quantile(rul, 0.50)
Q90 = np.quantile(rul, 0.90)

print("Quantiles:", Q10, Q50, Q90)


def rul_category(r):

    if r < Q10:
        return 0
    elif r < Q50:
        return 1
    elif r < Q90:
        return 2
    else:
        return 3


categories = np.array([rul_category(r) for r in rul])


# TASK 1 – SEGMENTATION

def segment_signal(signal, start, end, threshold, segments):

    segment = signal[start:end]

    if len(segment) < 20:
        segments.append((start, end))
        return

    variance = np.var(segment)

    if variance > threshold:

        mid = (start + end) // 2

        segment_signal(signal, start, mid, threshold, segments)
        segment_signal(signal, mid, end, threshold, segments)

    else:
        segments.append((start, end))


def run_segmentation(signal, threshold=0.5):

    segments = []

    segment_signal(signal, 0, len(signal), threshold, segments)

    return segments


# select 10 sensors
sensor_cols = [c for c in df.columns if "sensor" in c]
selected_sensors = sensor_cols[:10]

print("\nTASK 1: SEGMENTATION")

for sensor in selected_sensors:

    signal = df[sensor].values

    segments = run_segmentation(signal)

    print(sensor, "segments:", len(segments))

    plt.figure()
    plt.plot(signal)

    for s, e in segments:
        plt.axvline(s, color="red")

    plt.title(sensor)
    plt.show()


# TASK 2 – CLUSTERING

X = df[sensor_cols].values


def split_cluster(data, indices):

    subset = data[indices]

    variances = np.var(subset, axis=0)

    feature = np.argmax(variances)

    values = subset[:, feature]

    median = np.median(values)

    left = []
    right = []

    for idx in indices:

        if data[idx, feature] <= median:
            left.append(idx)
        else:
            right.append(idx)

    return left, right


def divide_conquer_clustering(data, k=4):

    clusters = [list(range(len(data)))]

    while len(clusters) < k:

        largest_cluster = max(clusters, key=len)

        clusters.remove(largest_cluster)

        left, right = split_cluster(data, largest_cluster)

        clusters.append(left)
        clusters.append(right)

    return clusters


print("\nTASK 2: CLUSTERING")

clusters = divide_conquer_clustering(X, 4)

for i, cluster in enumerate(clusters):

    cluster_labels = categories[cluster]

    unique, counts = np.unique(cluster_labels, return_counts=True)

    majority_class = unique[np.argmax(counts)]

    print(
        "Cluster",
        i,
        "size:",
        len(cluster),
        "majority RUL class:",
        majority_class
    )


# TASK 3 – KADANE ALGORITHM

def preprocess_signal(signal):

    d = np.abs(np.diff(signal))

    mean_d = np.mean(d)

    x = d - mean_d

    return x


def kadane(arr):

    max_sum = arr[0]
    current_sum = arr[0]

    start = end = temp = 0

    for i in range(1, len(arr)):

        if current_sum < 0:
            current_sum = arr[i]
            temp = i
        else:
            current_sum += arr[i]

        if current_sum > max_sum:
            max_sum = current_sum
            start = temp
            end = i

    return start, end, max_sum


print("\nTASK 3: KADANE ANALYSIS")

for sensor in sensor_cols:

    signal = df[sensor].values

    x = preprocess_signal(signal)

    start, end, max_sum = kadane(x)

    interval_categories = categories[start:end]

    if len(interval_categories) > 0:
        majority = np.bincount(interval_categories).argmax()
    else:
        majority = -1

    print(
        sensor,
        "max deviation interval:",
        start,
        "-",
        end,
        "majority RUL class:",
        majority
    )

#Segmentation toy array:
toy_signal = [1, 1, 1, 10, 10, 10]
segments = run_segmentation(toy_signal, threshold=5)
# Expected output: [(0,3),(3,6)]

#Clustering toy example:
toy_data = np.array([[1],[2],[10],[11]])
clusters = divide_conquer_clustering(toy_data, 2)
# Expected output: 2 clusters splitting small and large values

#Kadane toy example:
toy_arr = [1, -2, 3, 4, -1]
start, end, max_sum = kadane(toy_arr)
# Expected: start=2, end=3, max_sum=7
