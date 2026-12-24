import random
from tqdm import tqdm

import numpy as np
import torch
import torch.nn as nn


def init(module, weight_init, bias_init, gain=1):
    weight_init(module.weight.data, gain=gain)
    bias_init(module.bias.data)
    return module


class FunctionalNet(nn.Module):
    """
    Generating function f with functional parameter delta: a 3-layer MLP (hidden size 512).

    One network is shared by all variables. f_{delta, i} is specialised to variable i by row i of the
    adjacency matrix, which decides which of the preceding steps reach the network.
    """

    def __init__(self, step_dim, hidden_size=512):
        super(FunctionalNet, self).__init__()

        init_ = lambda m: init(m, nn.init.orthogonal_, lambda x: nn.init.constant_(x, 0), np.sqrt(2))

        self.step_dim = step_dim
        self.fs = nn.Sequential(
                init_(nn.Linear(step_dim, hidden_size)),
                nn.LeakyReLU(negative_slope = 0.1),
                init_(nn.Linear(hidden_size, hidden_size)),
                nn.LeakyReLU(negative_slope = 0.1),
                init_(nn.Linear(hidden_size, step_dim)))

    def forward(self, steps, owner, is_parent, batch_size):
        """
        steps (N, step_dim): the preceding steps of every sample in the batch, concatenated.
        owner (N,): the sample in the batch that each step belongs to.
        is_parent (N,): True if the step belongs to the parental set of its sample's target.

        Steps outside the parental set are masked out. The prediction is the average over the parental
        steps; a target without any parental step is predicted from an all-zero input.
        """
        steps, owner = steps[is_parent], owner[is_parent]

        output = torch.zeros(batch_size, self.step_dim, device=steps.device)
        output = output.index_add(0, owner, self.fs(steps))
        count = torch.bincount(owner, minlength=batch_size).unsqueeze(-1)
        empty_prediction = self.fs(torch.zeros(1, self.step_dim, device=steps.device))

        return torch.where(count > 0, output / count.clamp(min=1), empty_prediction)


class SCM:
    def __init__(self, configuration, number_of_objects, episodes, device):
        """
        configuration: (dict) The dictionary of args configuration.
        number_of_objects: (int) The number of variables M, i.e. the size of S_COAS.
        episodes: (list) Buffer B*. Each episode is a pair (steps, indexes): the (o, a) vectors, and I(o, a),
        the position of each step in S_COAS.
        """
        self.device = device
        self.episodes = [(torch.tensor(np.array(steps), dtype=torch.float32, device=device),
                          torch.tensor(indexes, dtype=torch.long, device=device)) for steps, indexes in episodes]

        # Every step from the 2nd one is predicted from the steps that lead to it
        self.samples = [(k, t) for k, (_, indexes) in enumerate(self.episodes) for t in range(1, len(indexes))]

        self.batch_size = configuration["batch_size"]
        self.training_f = configuration["training_f"]
        self.training_s = configuration["training_s"]
        self.beta = configuration["s_lr"]

        if configuration["eta_update"] not in ("paper", "descent"):
            raise ValueError(f"Unknown eta_update: {configuration['eta_update']}")
        self.eta_sign = 1 if configuration["eta_update"] == "paper" else -1

        self.f_nets = FunctionalNet(self.episodes[0][0].shape[1]).to(device)
        self.f_optimizer = torch.optim.Adam(self.f_nets.parameters(), lr=configuration["f_lr"])

        # Structural parameter: eta[i][j] is the causality from variable X_j to variable X_i
        self.eta = torch.rand((number_of_objects, number_of_objects), device=device)

    def sample_graph(self, eta):
        return torch.bernoulli(torch.sigmoid(eta))

    def sample_batch(self):
        samples = random.choices(self.samples, k=self.batch_size)
        lengths = torch.tensor([t for _, t in samples], device=self.device)

        steps = torch.cat([self.episodes[k][0][:t] for k, t in samples])
        causes = torch.cat([self.episodes[k][1][:t] for k, t in samples])
        owner = torch.repeat_interleave(torch.arange(len(samples), device=self.device), lengths)

        targets = torch.stack([self.episodes[k][0][t] for k, t in samples])
        effects = torch.stack([self.episodes[k][1][t] for k, t in samples])
        return steps, causes, owner, targets, effects

    def compute_loss(self, steps, causes, owner, targets, effects, edges):
        """
        MSE of every sample. edges (batch, M): row I(target) of the graph used for each sample.
        """
        # A variable is not its own cause
        is_parent = (edges[owner, causes] == 1) & (causes != effects[owner])
        prediction = self.f_nets(steps, owner, is_parent, len(targets))
        return ((prediction - targets) ** 2).mean(dim=-1)

    def train_f(self, wandb):
        """Fix eta and optimise delta."""
        loss = None
        for _ in tqdm(range(self.training_f)):
            graph = self.sample_graph(self.eta)
            steps, causes, owner, targets, effects = self.sample_batch()

            loss = self.compute_loss(steps, causes, owner, targets, effects, graph[effects]).mean()

            self.f_optimizer.zero_grad()
            loss.backward()
            self.f_optimizer.step()

            wandb.log({"loss_f": loss.item()})

    @torch.no_grad()
    def train_s(self, wandb):
        """
        Fix delta and optimise eta with
            eta_ij = eta_ij - beta * sum_h (sigmoid(eta_ij) - e_ij^(h)) * L_{delta, G^(h), i}

        One graph G^(h) is drawn for every sample. Only variables X_j that occur before the target are
        updated, because a cause has to precede its effect.

        With L being the MSE, this formula moves eta towards the graphs with a HIGHER loss, since
        d E[L] / d eta_ij = E[(e_ij - sigmoid(eta_ij)) * L]. eta_update = "descent" flips the sign, so that the
        loss is minimised. (In Ke et al., where the formula comes from, L is a likelihood.)
        """
        for _ in tqdm(range(self.training_s)):
            steps, causes, owner, targets, effects = self.sample_batch()
            edges = self.sample_graph(self.eta[effects])

            loss = self.compute_loss(steps, causes, owner, targets, effects, edges)

            occurs = torch.zeros_like(edges)
            occurs[owner, causes] = 1

            update = (torch.sigmoid(self.eta[effects]) - edges) * loss.unsqueeze(-1) * occurs
            self.eta.index_add_(0, effects, update, alpha=-self.beta * self.eta_sign)

            wandb.log({"loss_s": loss.mean().item()})

    def get_graph(self, causality_threshold):
        """
        e_ij = 1 if eta_ij > eta_ji and sigmoid(eta_ij) > causality_threshold, else 0.
        """
        return ((self.eta > self.eta.T) & (torch.sigmoid(self.eta) > causality_threshold)).int()
