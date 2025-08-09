import numpy as np 
import torch.nn as nn
import torch 
import random 

class CDQN(nn.Module):
    def __init__(self, state_dim, action_dim, atoms):
        self.atoms = atoms
        self.state_dim = state_dim
        self.action_dim = action_dim
        self.n_atoms = len(self.atoms)

        self.network = nn.Sequential(
            nn.Linear(self.state_dim, 256),
            nn.ReLU(),
            nn.Linear(256, 256),
            nn.ReLU(),
            nn.Linear(256, self.action_dim*self.n_atoms)
        )

    def forward(self, state, action=None):
        # state dimension = [batch_size, state_dim]
        logits = self.network(state) #[batch_size, action_dim*n_atoms]
        distributions = torch.softmax(logits.view(len(state), self.action_dim, self.n_atoms), dim = -1) #[batch_size, action_dim, n_atoms]
        q_values = (distributions * self.atoms).sum(-1) # [batch_size, action_dim]
        if action is None:
            action = torch.argmax(q_values, dim = -1)
        # For each state s_i in the batch, we return the action and the distribution for the correspoding (s_i, action) pair
        return action, distributions[torch.arange(len(state)), action]


