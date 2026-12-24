import numpy as np


def white_noise_observation():
    """
    White noise shown by the Noisy-TV, sampled from a standard normal distribution. Observations are uint8 images,
    so the range [-3, 3] is scaled to [0, 255].
    """
    noise = np.random.standard_normal((7, 7, 3))
    return np.clip((noise + 3) / 6 * 255, 0, 255).astype(np.uint8)
