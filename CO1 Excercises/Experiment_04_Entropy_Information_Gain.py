import math
import pandas as pd
from collections import Counter

# Sample classification dataset
data = pd.DataFrame({
    "Outlook": ["Sunny", "Sunny", "Overcast", "Rain", "Rain", "Rain",
                "Overcast", "Sunny", "Sunny", "Rain", "Sunny", "Overcast",
                "Overcast", "Rain"],
    "Wind": ["Weak", "Strong", "Weak", "Weak", "Weak", "Strong",
             "Strong", "Weak", "Weak", "Weak", "Strong", "Strong",
             "Weak", "Strong"],
    "Play": ["No", "No", "Yes", "Yes", "Yes", "No", "Yes",
             "No", "Yes", "Yes", "Yes", "Yes", "Yes", "No"]
})

def entropy(values):
    counts = Counter(values)
    total = len(values)
    return -sum((count / total) * math.log2(count / total)
                for count in counts.values())

def information_gain(frame, attribute, target):
    total_entropy = entropy(frame[target])
    weighted_entropy = 0
    for value, group in frame.groupby(attribute):
        weighted_entropy += (len(group) / len(frame)) * entropy(group[target])
    return total_entropy - weighted_entropy

target = "Play"
print("Dataset:\n", data)
print("\nEntropy of target:", round(entropy(data[target]), 4))

gains = {}
for attribute in ["Outlook", "Wind"]:
    gains[attribute] = information_gain(data, attribute, target)
    print("Information gain of", attribute, "=", round(gains[attribute], 4))

best = max(gains, key=gains.get)
print("\nAttribute with highest information gain:", best)
