from sklearn.feature_extraction.text import CountVectorizer
import os
import pandas as pd
import random

class Textprocess:
    def __init__(self):
        self.data_dir = './UsedData'  # Directory where data files are stored
        self.words = []  # Placeholder for storing words (if needed for future use)

    def _readdata(self, filename):  # Load data and labels from a file
        """
        Load each row of data and its corresponding label from a CSV file.

        :param filename: Name of the CSV file to read
        :return: Tuple of (data, labels) where 'data' is a list of features and 'labels' is a list of target values
        """
        path = os.path.join(self.data_dir, filename)  # Construct full file path
        df = pd.read_csv(path, sep=',', header=None, encoding="utf-8")  # Read CSV file into DataFrame
        data = []  # List to store feature data
        label = []  # List to store labels
        
        for index, line in df.iterrows():  # Iterate over each row in DataFrame
            temp = []  # Temporary list to store features for the current row
            for i in range(len(line)):  # Iterate over each column in the row
                if i > 0 and i < 10:  # Feature columns (assuming features are in columns 1 to 9)
                    temp.append(float(line[i]))  # Convert and add feature value to temp
                elif i == 10:  # Label column (assuming label is in column 10)
                    label.append(float(line[i]))  # Convert and add label value to label list
                    data.append(temp)  # Add the list of features to data
        
        return data, label  # Return processed data and labels

    def getData(self):
        """
        Read training and testing data from CSV files.

        :return: Tuple of (train_data, train_labels, test_data, test_labels) where 'train_data' and 'test_data' are lists of features,
                 and 'train_labels' and 'test_labels' are lists of corresponding labels
        """
        train_data, train_labels = self._readdata('train.csv')  # Read training data
        print("Finished reading training data")
        test_data, test_labels = self._readdata('test.csv')  # Read testing data
        print("Finished reading testing data")
        return train_data, train_labels, test_data, test_labels  # Return the data and labels
