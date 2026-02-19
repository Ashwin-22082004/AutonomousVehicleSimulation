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

device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

def evaluate_model(model, dev_iterator):
    '''
    Evaluates the model on the given data iterator.
    
    :param model: The model to evaluate
    :param dev_iterator: Data to evaluate
    :return: Ground truth and predicted values (accuracy)
    '''
    model.eval()
    all_pred = []
    all_y = []
    for i, batch in enumerate(dev_iterator):
        input_data = batch[0].float().to(device)  # Move input data to device
        label = batch[1].float().to(device)  # Move labels to device

        y_pred = model(input_data)  # Predict
        all_pred.extend(y_pred.detach().cpu().numpy())  # Detach and move predictions to CPU, convert to numpy
        temp = []
        for slabel in label.cpu().numpy():
            temp.append(slabel)
        all_y.extend(np.array(temp))  # Convert labels to numpy and extend list

    all_y = np.array(all_y).flatten()  # Flatten ground truth array
    all_pred = np.array(all_pred).flatten()  # Flatten predicted values array
    return all_y, all_pred

if __name__ == '__main__':
    config = my_config()  # Instantiate the configuration object
    data_class = mydata(config)  # Instantiate the data class
    dataset = Dataset(data_class, config)  # Instantiate the data preprocessing class

    dataset.load_data()  # Perform data preprocessing

    train_iterator = dataset.train_iterator  # Get the processed training data iterator
    dev_iterator = dataset.dev_iterator  # Get the processed development data iterator
    test_iterator = dataset.test_iterator  # Get the processed test data iterator

    # Initialize the model
    model = myModel(config)
    
    """
    Uncomment the following block if using multiple GPUs.
    
    if torch.cuda.device_count() > 3:  # Check if the computer has multiple GPUs
        print(f"Let's use {torch.cuda.device_count()} GPUs!")
        model = nn.DataParallel(model)  # Convert the model object to a multi-GPU parallel model
    """
    
    model = model.to(device)  # Move the model to the device

    # Load the pre-trained model
    model = torch.load("./model/Attention_acc.pth")
    model.to(device)  # Move the model to the device

    yt, yp = evaluate_model(model, test_iterator)  # Evaluate the model on the test data
    
    result = []
    for i in range(len(yt)):
        result.append([yt[i], yp[i]])  # Append ground truth and predicted values to result list
        
    absScore = 0
    for item in result:
        absScore += abs(item[0] - item[1])  # Calculate the absolute error
    print(absScore)

    # Save the results to a CSV file
    result = pd.DataFrame(result)
    result.to_csv("./result/predict_acc.csv", header=False, index=False, encoding="utf-8")
