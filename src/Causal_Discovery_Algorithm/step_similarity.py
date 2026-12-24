import numpy as np
import torch

from src.Causal_Discovery_Algorithm.AutoEncoder.image_encoder import VAE_MG, VAE_MH, image_normalize

FROZEN_LAKE_ENV = ["4x4FL", "8x8FL", "4x4FL_noisy_TV", "8x8FL_noisy_TV"]

MH_ENV = ["MH_1", "MH_2", "MH_3", "MH_4", "MH_5", "MH_6", "MH_7", "MH_8", "MH_9", "MH_10"]

R_ENV = ["R_1", "R_2", "R_3", "R_4", "R_5", "R_6"]


def load_encoder(configuration, model_dict):
    """
    Return the trained observation encoder, or None for the environments that compare raw observations.
    """
    env_name = configuration["env_name"]
    if env_name in FROZEN_LAKE_ENV or env_name in R_ENV:
        return None

    model = VAE_MH() if env_name in MH_ENV else VAE_MG()
    if model_dict["encoding_model"] is True:
        checkpoint = torch.load(f'model/model_VAE_{env_name}_{configuration["algorithm"]}_{configuration["train_datetime"]}.pth')
        model.load_state_dict(checkpoint['model_state_dict'])
    return model.encoder


class StepMatcher:
    """
    The function I of the paper: maps a step (o, a) to the index of the element it is similar to.

    is_sim((o, a), (o', a')) is
        - (o, a) == (o', a') in discrete state spaces (FrozenLake), where similarity is not used,
        - cos(o, o') > phi_sim and a == a' in discrete action spaces, o being the encoded observation,
        - cos((o, a), (o', a')) > phi_sim in continuous action spaces.
    """

    def __init__(self, env_name, threshold, encoder=None, steps=()):
        self.env_name = env_name
        self.threshold = threshold
        self.encoder = encoder
        self.vectors = []
        self.actions = []
        self.exact_index = {}
        for step in steps:
            self.add(step)

    def __len__(self):
        return len(self.actions)

    @torch.no_grad()
    def featurize(self, step):
        """Split a step into a unit vector, compared with the cosine, and a part that has to be equal."""
        if self.env_name in FROZEN_LAKE_ENV:
            return None, tuple(step)
        if self.env_name in R_ENV:
            vector, action = np.asarray(step, dtype=np.float64), ()
        elif self.env_name in MH_ENV:
            image = image_normalize(np.array(step[:1659]).reshape(21, 79), self.env_name)
            vector, action = self.encoder(image).mean(dim=0).numpy(), tuple(step[-10:])
        else:
            image = image_normalize(np.array(step[:147]).reshape(7, 7, 3), self.env_name)
            vector, action = self.encoder(image).flatten().numpy(), tuple(step[-7:])
        return vector / max(np.linalg.norm(vector), 1e-12), action

    def add(self, step, features=None):
        vector, action = self.featurize(step) if features is None else features
        if vector is None:
            self.exact_index[action] = len(self)
        self.vectors.append(vector)
        self.actions.append(action)

    def index(self, step, features=None):
        """Index of the most similar element, None if no element is similar."""
        if len(self) == 0:
            return None
        vector, action = self.featurize(step) if features is None else features
        if vector is None:
            return self.exact_index.get(action)

        similarity = np.array(self.vectors) @ vector
        similarity[[action != other for other in self.actions]] = -np.inf
        best = int(np.argmax(similarity))
        return best if similarity[best] > self.threshold else None
