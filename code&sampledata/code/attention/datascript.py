import pandas as pd
import os

# Read the main dataset
df = pd.read_csv("./UsedData/generaldata.csv", sep=',', header=None, encoding="utf-8")
rawdata = df.values.tolist()

retr = []
# Read the test dataset
tr = pd.read_csv("./UsedData/test.csv", sep=',', header=None, encoding="utf-8")
trdata = tr.values.tolist()
for tr_item in trdata:
    # Replace the second last item in the test data with the corresponding value from the main dataset
    tr_item[-2] = rawdata[int(tr_item[0])][-2]
    retr.append(tr_item)

# Save the modified test dataset
retr = pd.DataFrame(retr)
retr.to_csv("./UsedData/test.csv", header=False, index=False, encoding="utf-8")