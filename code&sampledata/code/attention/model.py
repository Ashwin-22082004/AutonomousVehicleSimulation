import torch
import torch.nn as nn
from config import my_config
import math

device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

class LayerNorm(nn.Module):
    def __init__(self, hidden_size, eps=1e-12):
        """Construct a layernorm module in the TF style (epsilon inside the square root)."""
        super(LayerNorm, self).__init__()
        self.weight = nn.Parameter(torch.ones(hidden_size)).to(device)
        self.bias = nn.Parameter(torch.zeros(hidden_size)).to(device)
        self.variance_epsilon = eps

    def forward(self, x):
        u = x.mean(-1, keepdim=True)
        s = (x - u).pow(2).mean(-1, keepdim=True)
        x = (x - u) / torch.sqrt(s + self.variance_epsilon)
        return self.weight * x + self.bias

class SelfAttention(nn.Module):
    def __init__(self, hidden_size, hidden_dropout_prob, features_num):
        super(SelfAttention, self).__init__()

        self.hidden_size = hidden_size
        
        self.embed_matrix = nn.Linear(features_num, hidden_size)
        self.embed_matrix.to(device)

        self.query = nn.Linear(hidden_size, hidden_size).to(device)
        self.key = nn.Linear(hidden_size, hidden_size).to(device)
        self.value = nn.Linear(hidden_size, hidden_size).to(device)

        # After self-attention, do a feedforward fully connected LayerNorm output
        self.dense = nn.Linear(hidden_size, hidden_size)
        self.dense.to(device)
        self.LayerNorm = LayerNorm(hidden_size, eps=1e-12)
        self.out_dropout = nn.Dropout(hidden_dropout_prob).to(device)

    def forward(self, input_tensor):
        # The input input_tensor is a three-dimensional tensor (batch_size, n, vector for each word)
        
        # First, use the embedding matrix to convert the input into embeddings
        input_tensor = self.embed_matrix(input_tensor)
        
        query_layer = self.query(input_tensor)
        key_layer = self.key(input_tensor)
        value_layer = self.value(input_tensor)

        # Take the dot product between "query" and "key" to get the raw attention scores.
        attention_scores = torch.matmul(query_layer, key_layer.transpose(1, 2))

        attention_scores = attention_scores / math.sqrt(self.hidden_size)
        # Normalize the attention scores to probabilities.
        attention_probs = nn.Softmax(dim=-1)(attention_scores)
        
        # Compute the weighted sum of the values using the attention probabilities
        values = torch.matmul(attention_probs, value_layer).to(device)
        
        # Apply layer normalization
        values = self.LayerNorm(values + value_layer)
        
        # Pass through a fully connected layer and apply non-linearity
        hidden_states = self.dense(values)
        hidden_states = nn.LeakyReLU()(hidden_states)
        
        # Apply dropout
        hidden_states = self.out_dropout(hidden_states)
        
        # Apply layer normalization again
        hidden_states = self.LayerNorm(hidden_states + values)

        return hidden_states

class MultiHeadAttention(nn.Module):
    def __init__(self, num_attention_heads, hidden_size, hidden_dropout_prob, features_num):
        super(MultiHeadAttention, self).__init__()
        self.num_attention_heads = num_attention_heads
        
        # Create multiple self-attention heads
        attention_list = []
        for i in range(num_attention_heads):
            attention_list.append(SelfAttention(hidden_size, hidden_dropout_prob, features_num))
        self.attnets = nn.ModuleList(attention_list)
        
        # Fully connected layer to combine multiple attention heads
        self.dense = nn.Linear(num_attention_heads * hidden_size, hidden_size).to(device)
        self.LeakyReLU = nn.LeakyReLU()

    def forward(self, input_tensor):
        # Create multiple single attention results
        values_list = []
        for i in range(self.num_attention_heads):
            value = self.attnets[i](input_tensor)
            values_list.append(value)

        # Concatenate multiple values together
        concat_values = torch.cat(values_list, dim=-1)
        
        # Pass through a fully connected layer and apply non-linearity
        hidden_states = self.dense(concat_values)
        hidden_states = self.LeakyReLU(hidden_states)

        return hidden_states

class myModel(nn.Module):
    def __init__(self, config: my_config):
        super(myModel, self).__init__()  # Initialize
        self.config = config
        
        # Initialize multi-head attention
        self.attention = MultiHeadAttention(config.num_attention_heads, config.hidden_size, config.dropout, config.features)
        
        # Create a sequential model for fully connected layers
        self.fnnet = nn.Sequential()
        for i in range(config.num_layers):
            if i == 0 and config.num_layers > 1:
                self.fnnet.add_module("linear_att_" + str(i), nn.Linear(self.config.hidden_size, self.config.num_fc_layer_cells).to(device))
                self.fnnet.add_module("relu_" + str(i), nn.LeakyReLU())
            elif i == 0 and config.num_layers == 1:
                self.fnnet.add_module("linear_att_" + str(i), nn.Linear(self.config.hidden_size, self.config.output_size).to(device))
            elif i == config.num_layers - 1:
                self.fnnet.add_module("linear_att_" + str(i), nn.Linear(self.config.num_fc_layer_cells, self.config.output_size).to(device))
            else:
                self.fnnet.add_module("linear_att_" + str(i), nn.Linear(self.config.num_fc_layer_cells, self.config.num_fc_layer_cells).to(device))
                self.fnnet.add_module("relu_" + str(i), nn.LeakyReLU())
        
        # Final linear layer to output the result
        self.finalLinear = nn.Linear(self.config.features, self.config.output_size)
        self.finalLinear.to(device)

    def forward(self, x):
        # Pass through multi-head attention
        hidden_representations = self.attention(x)
        
        x = hidden_representations
        
        # Pass through fully connected layers
        x = self.fnnet(x)
        
        x = x.reshape(x.size()[0], x.size()[1])

        # Add another linear layer to output the result
        x = self.finalLinear(x)

        return x
