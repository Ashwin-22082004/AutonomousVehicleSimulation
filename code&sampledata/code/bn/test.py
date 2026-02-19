from dataset import mydata, Dataset
from model import myModel
from config import my_config
import torch
import torch.nn as nn
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix
from torchsummary import summary

device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")  # Set the device to GPU if available, otherwise use CPU

def evaluate_model(model, dev_iterator):
    """
    Evaluate the model's performance on the validation or test set.
    
    :param model: The model to evaluate
    :param dev_iterator: DataLoader object providing batches of data for evaluation
    :return: Tuple containing arrays of true labels and predicted values
    """
    model.eval()  # Set the model to evaluation mode
    all_pred = []  # List to store predictions
    all_y = []  # List to store true labels
    
    for i, batch in enumerate(dev_iterator):
        input_data = batch[0].float().to(device)  # Move input data to the appropriate device
        label = batch[1].float().to(device)  # Move labels to the appropriate device

        y_pred = model(input_data)  # Make predictions
        
        all_pred.extend(y_pred.detach().cpu().numpy())  # Collect predictions
        temp = [slabel for slabel in label.cpu().numpy()]  # Convert labels to numpy and store
        all_y.extend(np.array(temp))
    
    all_y = np.array(all_y).flatten()  # Flatten arrays
    all_pred = np.array(all_pred).flatten()
    
    return all_y, all_pred

if __name__ == '__main__':
    config = my_config()  # Instantiate the configuration object
    data_class = mydata(config)  # Instantiate the data handling class
    dataset = Dataset(data_class, config)  # Instantiate the data preprocessing class

    dataset.load_data()  # Perform data preprocessing

    train_iterator = dataset.train_iterator  # DataLoader for training data
    dev_iterator = dataset.dev_iterator  # DataLoader for validation data
    test_iterator = dataset.test_iterator  # DataLoader for test data

    # Initialize the model
    model = myModel(config)
    """
    # Optional: Uncomment to use multiple GPUs if available
    if torch.cuda.device_count() > 3:
        print(f"Let's use {torch.cuda.device_count()} GPUs!")
        model = nn.DataParallel(model)  # Convert the model to use multiple GPUs
    """
    model = torch.load("./model/BP_jerk.pth")  # Load the trained model from a file
    model.to(device)  # Move model to the appropriate device

    # Evaluate the model on the test data
    yt, yp = evaluate_model(model, test_iterator)
    
    # Calculate the absolute error
    result = []
    for i in range(len(yt)):
        result.append([yt[i], yp[i]])
        
    absScore = sum(abs(item[0] - item[1]) for item in result)
    print(absScore)  # Print the total absolute error

    # Save the results to a CSV file
    result = pd.DataFrame(result)
    result.to_csv("./result/predict_jerk.csv", header=False, index=False, encoding="utf-8")
