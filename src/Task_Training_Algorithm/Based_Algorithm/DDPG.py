import copy

import torch
import torch.nn as nn
import torch.optim as optim

device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

# Same architecture and hyperparameters as the DDPG+HER baseline (see HERAlgorithm.py)
HIDDEN_SIZE = 512
TAU = 0.05

def hidden_layers(input_dim):
    return [nn.Linear(input_dim, HIDDEN_SIZE), nn.ReLU(),
            nn.Linear(HIDDEN_SIZE, HIDDEN_SIZE), nn.ReLU(),
            nn.Linear(HIDDEN_SIZE, HIDDEN_SIZE), nn.ReLU()]

class Actor(nn.Module):
    def __init__(self, state_dim, action_dim, goal_dim, action_bounds, offset):
        super(Actor, self).__init__()
        # actor
        self.actor = nn.Sequential(
                        *hidden_layers(state_dim + goal_dim),
                        nn.Linear(HIDDEN_SIZE, action_dim),
                        nn.Tanh()
                        )
        # max value of actions
        self.action_bounds = action_bounds
        self.offset = offset
        
    def forward(self, state, goal):
        return (self.actor(torch.cat([state, goal], 1)) * self.action_bounds) 


class Critic(nn.Module):
    def __init__(self, state_dim, action_dim, goal_dim, H):
        super(Critic, self).__init__()
        # Two UVFA critics
        self.critics = nn.ModuleList([nn.Sequential(
                        *hidden_layers(state_dim + action_dim + goal_dim),
                        nn.Linear(HIDDEN_SIZE, 1),
                        nn.Sigmoid()
                        ) for _ in range(2)])
        self.H = H
        
    def forward(self, state, action, goal):
        # rewards are in range [-H, 0]
        inputs = torch.cat([state, goal, action], 1)
        return [-critic(inputs) * self.H for critic in self.critics]
    
class DDPG:
    def __init__(self, state_dim, action_dim, goal_dim, action_bounds=None, offset=None, lr=None, H=None):
        
        self.actor = Actor(state_dim, action_dim, goal_dim, action_bounds, offset).to(device)
        self.actor_optimizer = optim.Adam(self.actor.parameters(), lr=lr)
        
        self.critic = Critic(state_dim, action_dim, goal_dim, H).to(device)
        self.critic_optimizer = optim.Adam(self.critic.parameters(), lr=lr)
        
        self.reset_target_networks()
        
        self.mseLoss = torch.nn.MSELoss()
    
    def reset_target_networks(self):
        self.actor_target = copy.deepcopy(self.actor)
        self.critic_target = copy.deepcopy(self.critic)
    
    @torch.no_grad()
    def update_target_networks(self):
        for network, target in [(self.actor, self.actor_target), (self.critic, self.critic_target)]:
            for param, target_param in zip(network.parameters(), target.parameters()):
                target_param.lerp_(param, TAU)
    
    def select_action(self, state, goal):
        state = torch.FloatTensor(state.reshape(1, -1)).to(device)
        goal = torch.FloatTensor(goal.reshape(1, -1)).to(device)
        return self.actor(state, goal).detach().cpu().data.numpy().flatten()
    
    def update(self, buffer, n_iter, batch_size):
        
        for i in range(n_iter):
            # Sample a batch of transitions from replay buffer:
            state, action, reward, next_state, goal, gamma, done = buffer.sample(batch_size)
            
            # convert np arrays into tensors
            state = torch.FloatTensor(state).to(device)
            action = torch.FloatTensor(action).to(device)
            reward = torch.FloatTensor(reward).reshape((batch_size,1)).to(device)
            next_state = torch.FloatTensor(next_state).to(device)
            goal = torch.FloatTensor(goal).to(device)
            gamma = torch.FloatTensor(gamma).reshape((batch_size,1)).to(device)
            done = torch.FloatTensor(done).reshape((batch_size,1)).to(device)
            
            # select next action
            next_action = self.actor_target(next_state, goal).detach()
            
            # Compute target Q-value:
            target_Q = torch.min(*self.critic_target(next_state, next_action, goal)).detach()
            target_Q = reward + ((1-done) * gamma * target_Q)
            
            # Optimize Critic:
            critic_loss = sum(self.mseLoss(current_Q, target_Q) for current_Q in self.critic(state, action, goal))
            self.critic_optimizer.zero_grad()
            critic_loss.backward()
            self.critic_optimizer.step()
            
            # Compute actor loss:
            actor_loss = -self.critic(state, self.actor(state, goal), goal)[0].mean()
            
            # Optimize the actor
            self.actor_optimizer.zero_grad()
            actor_loss.backward()
            self.actor_optimizer.step()
            
            self.update_target_networks()
                
                
    def save(self, directory, name):
        torch.save(self.actor.state_dict(), '%s/%s_actor.pth' % (directory, name))
        torch.save(self.critic.state_dict(), '%s/%s_crtic.pth' % (directory, name))
        
    def load(self, directory, name):
        self.actor.load_state_dict(torch.load('%s/%s_actor.pth' % (directory, name), map_location='cpu'))
        self.critic.load_state_dict(torch.load('%s/%s_crtic.pth' % (directory, name), map_location='cpu'))
        self.reset_target_networks()
