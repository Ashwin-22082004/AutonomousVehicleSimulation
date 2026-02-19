import pandas as pd
import os
import torch
from torch.utils.data import TensorDataset, DataLoader, RandomSampler, SequentialSampler

device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

class mydata(object):
    def __init__(self, config):
        self.data_dir = './UsedData'  # Directory where the data is stored
        self.config = config  # Configuration settings

    def _generator(self, filename):  # Load each line of data and its label
        path = os.path.join(self.data_dir, filename)
        df = pd.read_csv(path, sep=',', header=None, encoding="utf-8")
        data = []
        label = []
        for index, line in df.iterrows():
            # The data consists of 2 parts, data (n, 1) and label
            temp = []
            for i in range(len(line)):
                if i > 0 and i < 10:
                    a = [0 for _ in range(self.config.features)]
                    a[i - 1] = float(line[i])
                    temp.append(a)
                elif i == 11:
                    label.append(float(line[i]))
                    data.append(temp)

        return data, label

    def load_train_data(self):  # Load training data
        return self._generator('train.csv')

    def load_dev_data(self):  # Load development data
        return self._generator('test.csv')

    def load_test_data(self):  # Load test data
        return self._generator('test.csv')


class Dataset(object):
    def __init__(self, dataset: mydata, config):
        self.dataset = dataset
        self.config = config  # Configuration settings

    def load_data(self):
        # Load data
        train_lines, train_labels = self.dataset.load_train_data()
        dev_lines, dev_labels = self.dataset.load_dev_data()
        test_lines, test_labels = self.dataset.load_test_data()

        print("Finished data load")

        # Convert data to tensors
        input_train_data = torch.tensor(train_lines, device=device)
        input_dev_data = torch.tensor(dev_lines, device=device)
        input_test_data = torch.tensor(test_lines, device=device)

        train_labels = torch.tensor(train_labels, device=device)
        dev_labels = torch.tensor(dev_labels, device=device)
        test_labels = torch.tensor(test_labels, device=device)

        print("Completed data preprocessing")

        # Create DataLoader for training data
        train_data = TensorDataset(input_train_data, train_labels)
        train_sampler = RandomSampler(train_data)
        self.train_iterator = DataLoader(train_data, sampler=train_sampler, batch_size=self.config.batch_size)

        # Create DataLoader for development data
        dev_data = TensorDataset(input_dev_data, dev_labels)
        dev_sampler = SequentialSampler(dev_data)
        self.dev_iterator = DataLoader(dev_data, sampler=dev_sampler, batch_size=self.config.batch_size)

        # Create DataLoader for test data
        test_data = TensorDataset(input_test_data, test_labels)
        test_sampler = SequentialSampler(test_data)
        self.test_iterator = DataLoader(test_data, sampler=test_sampler, batch_size=self.config.batch_size)

        print(f"Loaded {len(train_data)} training examples")
        print(f"Loaded {len(dev_data)} development examples")
        print(f"Loaded {len(test_data)} test examples")
