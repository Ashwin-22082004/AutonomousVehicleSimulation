from dataset import mydata, Dataset
from model import myModel
from config import my_config
import torch
import torch.nn as nn
import numpy as np
from sklearn.metrics import accuracy_score
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix
from torch.optim.lr_scheduler import StepLR
from torchsummary import summary

device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

def run_epoch(model, train_iterator, dev_iterator, optimizer, loss_fn):
    '''
    Train the model for one epoch.
    
    :param model: The model to train
    :param train_iterator: Training data iterator
    :param dev_iterator: Validation data iterator
    :param optimizer: Optimizer
    :param loss_fn: Loss function
    '''
    
    model.train()  # Set the model to training mode

    losses = []
    for i, batch in enumerate(train_iterator):
        input_data = batch[0].float().to(device)  # Move input data to device
        label = batch[1].float().to(device)  # Move labels to device
        
        optimizer.zero_grad()  # Clear gradients

        pred = model(input_data)  # Make predictions

        pred = pred.view(-1)  # Reshape predictions

        loss = loss_fn(pred, label)  # Calculate loss

        loss.backward()  # Backpropagation
        losses.append(loss.data.cpu().numpy())  # Record loss
        optimizer.step()  # Optimize once

        # Print batch-level log
        print(f"[step = {i + 1}] loss: {loss:.3f}")

def evaluate_model(model, dev_iterator):
    '''
    Evaluate the model.
    
    :param model: The model to evaluate
    :param dev_iterator: Data to evaluate
    :return: Ground truth and predicted values (accuracy)
    '''
    model.eval()  # Set the model to evaluation mode
    all_pred = []
    all_y = []
    for i, batch in enumerate(dev_iterator):
        input_data = batch[0].float().to(device)  # Move input data to device
        label = batch[1].float().to(device)  # Move labels to device

        y_pred = model(input_data)  # Make predictions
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
    
    # Uncomment the following block if using multiple GPUs
    """
    if torch.cuda.device_count() > 3:  # Check if the computer has multiple GPUs
        print(f"Let's use {torch.cuda.device_count()} GPUs!")
        model = nn.DataParallel(model)  # Convert the model object to a multi-GPU parallel model
    """
    
    model = model.to(device)  # Move the model to the device
    
    print(summary(model, (9, 9)))  # Print model summary

    optimizer = torch.optim.Adam(model.parameters(), lr=config.lr)  # Initialize the optimizer
    loss_fn = nn.MSELoss()  # Define the loss function
    
    torch.manual_seed(config.seeds)  # Set random seed for reproducibility
    torch.cuda.manual_seed_all(config.seeds)  # Set random seed for all GPUs

    y = []

    for i in range(config.epoch):  # Train for the specified number of epochs
        print(f'epoch: {i + 1}')
        run_epoch(model, train_iterator, dev_iterator, optimizer, loss_fn)  # Train for one epoch

        # Evaluate the model after each training epoch
        yt, yp = evaluate_model(model, dev_iterator)
        
        score = 0
        for j in range(len(yt)):
            score += abs(yt[j] - yp[j])  # Calculate absolute error
        y.append(score)
        
        print(f"Loss value for this epoch: {score}")
        
    # Save the trained model
    torch.save(model, "./model/Attention_acc.pth") 

    # Plot the training loss
    x = [i for i in range(1, len(y) + 1)]
    fig = plt.figure()
    plt.plot(x, y, marker='o', markersize=4)
    plt.xticks(x)
    plt.savefig("./result/MSEloss_acc.png")
