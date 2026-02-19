import pandas as pd
import random

# Initialize a list to store processed results
result = []

# Load the data from the CSV file
df = pd.read_csv("UsedData/total_data.csv")  # 'total_data.csv' is used for clarity
datas = df.values.tolist()  # Convert DataFrame to a list of lists

# Process each data entry by excluding the first column
for data in datas:
    result.append(data[1:])

# Shuffle the data randomly to ensure a diverse training and test set
random.shuffle(datas)

# Split the data into training and testing sets
train = datas[0:200]  # First 200 entries for training
test = datas[200:]    # Remaining entries for testing

# Convert the training and testing sets back to DataFrames
train = pd.DataFrame(train)
test = pd.DataFrame(test)

# Save the training and testing data to CSV files
train.to_csv("UsedData/train.csv", index=False, header=False)  # Save training data without header
test.to_csv("UsedData/test.csv", index=False, header=False)    # Save testing data without header
