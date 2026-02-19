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

device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")  # Set device to GPU if available, otherwise CPU

def run_epoch(model, train_iterator, dev_iterator, optimizer, loss_fn):
    """
    Train the model for one epoch.

    :param model: The model to train
    :param train_iterator: DataLoader for training data
    :param dev_iterator: DataLoader for validation data
    :param optimizer: Optimizer for updating model parameters
    :param loss_fn: Loss function to calculate the loss
    """
    model.train()  # Set the model to training mode

    losses = []  # List to store loss values
    for i, batch in enumerate(train_iterator):
        input_data = batch[0].float().to(device)  # Move input data to the appropriate device
        label = batch[1].float().to(device)  # Move labels to the appropriate device
        
        optimizer.zero_grad()  # Zero the gradients of the optimizer

        pred = model(input_data)  # Perform prediction

        pred = pred.view(-1)  # Flatten predictions

        loss = loss_fn(pred, label)  # Calculate the loss

        loss.backward()  # Backpropagate the error
        losses.append(loss.data.cpu().numpy())  # Record the loss value
        optimizer.step()  # Update model parameters

        # Print loss for the current batch
        print(f"[step = {i + 1}] loss: {loss:.3f}")

def evaluate_model(model, dev_iterator):
    """
    Evaluate the model on the validation or test data.

    :param model: The model to evaluate
    :param dev_iterator: DataLoader for validation or test data
    :return: Tuple of true labels and predicted values
    """
    model.eval()  # Set the model to evaluation mode
    all_pred = []  # List to store all predictions
    all_y = []  # List to store all true labels
    
    for i, batch in enumerate(dev_iterator):
        input_data = batch[0].float().to(device)  # Move input data to the appropriate device
        label = batch[1].float().to(device)  # Move labels to the appropriate device

        y_pred = model(input_data)  # Perform prediction
        
        all_pred.extend(y_pred.detach().cpu().numpy())  # Collect predictions
        all_y.extend(label.cpu().numpy())  # Collect true labels
    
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
    
    # Optional: Uncomment to use multiple GPUs if available
    """
    if torch.cuda.device_count() > 3:  # Check if multiple GPUs are available
        print(f"Let's use {torch.cuda.device_count()} GPUs!")
        model = nn.DataParallel(model)  # Convert the model to use multiple GPUs
    """
    model = model.to(device)  # Move the model to the appropriate device
    
    print(summary(model, (9,9)))  # Print a summary of the model architecture

    optimizer = torch.optim.Adam(model.parameters(), lr=config.lr)  # Initialize the Adam optimizer
    loss_fn = nn.MSELoss()  # Mean Squared Error Loss
    
    # Set random seeds for reproducibility
    torch.manual_seed(config.seeds)
    torch.cuda.manual_seed_all(config.seeds)

    y = []  # List to store loss values for each epoch

    for i in range(config.epoch):
        print(f'Epoch: {i + 1}')
        run_epoch(model, train_iterator, dev_iterator, optimizer, loss_fn)

        # Evaluate the model after each epoch
        yt, yp = evaluate_model(model, dev_iterator)
        
        # Calculate total absolute error
        score = sum(abs(yt[j] - yp[j]) for j in range(len(yt)))
        y.append(score)
        
        print(f"Loss value for this epoch: {score}")
        
    # Save the trained model
    torch.save(model, "./model/BP_jerk.pth") 

    # Plot the training loss over epochs
    x = [i for i in range(1, len(y) + 1)]
    fig = plt.figure()
    plt.plot(x, y, marker='o', markersize=4)
    plt.xticks(x)
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.title('Training Loss Over Epochs')
    plt.savefig("./result/MSEloss_jerk.png")  # Save the plot as an image
