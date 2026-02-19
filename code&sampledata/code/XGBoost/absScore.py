import pandas as pd

# Load the CSV file into a DataFrame
df = pd.read_csv("./result/predict_jerk.csv", sep=',', header=None, encoding="utf-8")

# Initialize a variable to keep track of the total absolute score
score = 0

# Iterate over each row in the DataFrame
for index, line in df.iterrows():
    # Calculate the absolute difference between the true value (line[0]) and the predicted value (line[1])
    # and accumulate it to the score
    score += abs(line[0] - line[1])

# Print the final total absolute score
print(score)
