import torch
import torch.nn as nn
from config import my_config
import math

device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")  # Set the device to GPU if available, otherwise CPU

class myModel(nn.Module):
    def __init__(self, config: my_config):
        super(myModel, self).__init__()  # Initialize the parent class (nn.Module)
        
        self.config = config  # Save the configuration for later use
        
        self.fnnet = nn.Sequential()  # Create a sequential container for the layers
        
        for i in range(config.num_layers):
            # Create layers according to the number of layers specified in the config
            
            if i == 0 and config.num_layers > 1:
                # For the first layer, if there are more layers, create a Linear layer
                self.fnnet.add_module("linear_att_" + str(i), nn.Linear(self.config.features, self.config.num_fc_layer_cells).to(device))
                self.fnnet.add_module("relu_" + str(i), nn.LeakyReLU())  # Add LeakyReLU activation
                
            elif i == 0 and config.num_layers == 1:
                # For the first and only layer, create a Linear layer directly to the output size
                self.fnnet.add_module("linear_att_" + str(i), nn.Linear(self.config.features, self.config.output_size).to(device))
                
            elif i == config.num_layers - 1:
                # For the last layer, create a Linear layer to the output size
                self.fnnet.add_module("linear_att_" + str(i), nn.Linear(self.config.num_fc_layer_cells, self.config.output_size).to(device))
                
            else:
                # For intermediate layers, create a Linear layer followed by a LeakyReLU activation
                self.fnnet.add_module("linear_att_" + str(i), nn.Linear(self.config.num_fc_layer_cells, self.config.num_fc_layer_cells).to(device))
                self.fnnet.add_module("relu_" + str(i), nn.LeakyReLU())

    def forward(self, x):
        """
        Forward pass of the model.
        
        :param x: Input tensor
        :return: Output tensor after passing through the network
        """
        # Pass the input through the sequential container
        x = self.fnnet(x)
        
        return x  # Return the output tensor
