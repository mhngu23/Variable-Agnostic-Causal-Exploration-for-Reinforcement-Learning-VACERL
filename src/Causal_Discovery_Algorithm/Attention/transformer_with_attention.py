from tqdm import tqdm
import torch
import torch.nn as nn
import wandb
                      
FROZEN_LAKE_ENV = ["4x4FL", "8x8FL", "4x4FL_noisy_TV", "8x8FL_noisy_TV"]

MH_ENV = ["MH_1", "MH_2", "MH_3", "MH_4", "MH_5", "MH_6", "MH_7", "MH_8", "MH_9", "MH_10"]

R_ENV_1 = ["R_1"]

R_ENV_2 = ["R_2", "R_3", "R_4", "R_5", "R_6"]


def update_attention_dictionary(dict_attention_state_action, input_sequence, attention_weights, env_name):
    attention_weights = tuple(attention_weights.detach().numpy())
    if env_name in FROZEN_LAKE_ENV:
        for i in range(len(input_sequence)): 
            key = tuple(input_sequence[i].detach().numpy())
            if key in dict_attention_state_action.keys():
                [current_value, current_count, _, _] = dict_attention_state_action[key]
                new_value = float(attention_weights[i])
                current_count += 1
                dict_attention_state_action[key] = [max(current_value, new_value), current_count, int(key[0]), int(key[1])] 
            else:
                dict_attention_state_action[key] = [float(attention_weights[i]), 1, int(key[0]), int(key[1])]
    elif env_name in MH_ENV:
        for i in range(len(input_sequence)): 
            key = tuple(input_sequence[i].detach().numpy())
            if key in dict_attention_state_action.keys():
                [current_value, current_count, _, _] = dict_attention_state_action[key]
                new_value = float(attention_weights[i])
                current_count += 1
                dict_attention_state_action[key] = [max(current_value, new_value), current_count, key[0:1659], key[1659:1669]] 
            else:
                dict_attention_state_action[key] = [float(attention_weights[i]), 1, key[0:1659], key[1659: 1669]]
    elif env_name in R_ENV_1:
        for i in range(len(input_sequence)): 
            key = tuple(input_sequence[i].detach().numpy())
            if key in dict_attention_state_action.keys():
                [current_value, current_count, _, _] = dict_attention_state_action[key]
                new_value = float(attention_weights[i])
                current_count += 1
                dict_attention_state_action[key] = [max(current_value, new_value), current_count, key[0:10], key[10:14]] 
            else:
                dict_attention_state_action[key] = [float(attention_weights[i]), 1, key[0:10], key[10:14]]

    elif env_name in R_ENV_2:
        for i in range(len(input_sequence)): 
            key = tuple(input_sequence[i].detach().numpy())
            if key in dict_attention_state_action.keys():
                [current_value, current_count, _, _] = dict_attention_state_action[key]
                new_value = float(attention_weights[i])
                current_count += 1
                dict_attention_state_action[key] = [max(current_value, new_value), current_count, key[0:25], key[25:29]] 
            else:
                dict_attention_state_action[key] = [float(attention_weights[i]), 1, key[0:25], key[25: 29]]
    else: 
        for i in range(len(input_sequence)): 
            key = tuple(input_sequence[i].detach().numpy())
            if key in dict_attention_state_action.keys():
                [current_value, current_count, _, _] = dict_attention_state_action[key]
                new_value = float(attention_weights[i])
                current_count += 1
                dict_attention_state_action[key] = [max(current_value, new_value), current_count, key[0:147], key[147:154]] 
            else:
                dict_attention_state_action[key] = [float(attention_weights[i]), 1, key[0:147], key[147:154]]
    
    return dict_attention_state_action

class TransformerModel(nn.Module):
    """
    Predict the last step of an episode from the steps before it.

    Each step (o, a) goes through a learned embedding. The decoder is queried with a learned token, so the
    model never sees the step that it has to predict.
    """

    def __init__(self, input_dim, nhead, num_encoder_layers, num_decoder_layers, hidden_size, dropout):
        super(TransformerModel, self).__init__()

        self.embedding = nn.Linear(input_dim, hidden_size)
        self.query = nn.Parameter(torch.randn(1, 1, hidden_size))
        self.transformer = nn.Transformer(
            d_model=hidden_size,
            nhead=nhead,
            num_encoder_layers=num_encoder_layers,
            num_decoder_layers=num_decoder_layers,
            dim_feedforward=hidden_size,
            dropout=dropout
        )
        self.output = nn.Linear(hidden_size, input_dim)

    def forward(self, steps):
        """steps (T-1, input_dim) -> prediction of the last step (input_dim,)"""
        src = self.embedding(steps).unsqueeze(1)
        return self.output(self.transformer(src, self.query)).flatten()

    @torch.no_grad()
    def attention_score(self, steps):
        """
        Self-attention softmax(QK^T / sqrt(d_k)) of the last encoder layer, from the last input step to every
        step, averaged over the heads. Computed without dropout, which would zero out some of the scores.
        """
        was_training = self.training
        self.eval()
        x = self.embedding(steps).unsqueeze(1)
        *layers, last_layer = self.transformer.encoder.layers
        for layer in layers:
            x = layer(x)
        _, weights = last_layer.self_attn(x, x, x, need_weights=True, average_attn_weights=True)
        self.train(was_training)
        return weights[0, -1]

def train_attention(buffer, model_dict, env_name, lr, train_datetime, algorithm, num_attention): 
    X = []
    y = []

    # Define your transformer model
    
    input_dim = 154
    if env_name in FROZEN_LAKE_ENV:
        input_dim = 2
    elif env_name in MH_ENV:
        input_dim = 1669
    elif env_name in R_ENV_1:
        input_dim = 14
    elif env_name in R_ENV_2:
        input_dim = 29

    nhead = 2  # Number of attention heads
    num_encoder_layers = 2  # Number of encoder layers
    num_decoder_layers = 2  # Number of decoder layers
    hidden_size = 128  # Dimension of the step embedding and of the feedforward layer
    dropout = 0.1  # Dropout rate

    for episode in buffer:
        if len(episode) < 2: # There is no step before the last one
            continue
        inp_seq = episode[:-1]
        out_seq = episode[-1]
        X.append(torch.tensor(inp_seq))
        y.append(torch.tensor(out_seq))

    # if model_dict["attention_model"] is False:
    model = TransformerModel(input_dim, nhead, num_encoder_layers, num_decoder_layers, hidden_size, dropout)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    if model_dict["attention_model"] is True:
        checkpoint = torch.load(f'model/model_Transformer_{env_name}_{algorithm}_{num_attention}_{train_datetime}.pth')
        model.load_state_dict(checkpoint['model_state_dict'])
        optimizer.load_state_dict(checkpoint['optimizer_state_dict'])

    criterion = nn.MSELoss() 

    # Training loop
    dict_attention_state_action = {}
    if env_name in MH_ENV:
        index = 3
    elif env_name in R_ENV_1 or env_name in R_ENV_2:
        index = 3
    else:
        index = max(1, 10000//max(1, len(X)))
        
    for i in tqdm(range(index)):
        for input_sequence, target_output in zip(X, y):

            input_sequence_t = input_sequence.float()
            target_output_t = target_output.float()

            # The attention scores are only collected in the last training iteration
            if i == index-1:
                attention_weights = model.attention_score(input_sequence_t)
                update_attention_dictionary(dict_attention_state_action, input_sequence, attention_weights, env_name)

            predict_output = model(input_sequence_t)
            loss = criterion(predict_output, target_output_t)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            wandb.log({"loss_attention": loss.item()})

    for item in dict_attention_state_action.keys():
        [current_value, current_count, state, action] = dict_attention_state_action[item]
        dict_attention_state_action[item] = [current_value, state, action]
    
    # Sort the dictionary from lowest to highest value according to their value
    sorted_dict_attention_state_action = dict(sorted(dict_attention_state_action.items(), key=lambda item: item[1][0]))
    print(f"Number of analyse steps: {len(sorted_dict_attention_state_action)}")

    model_dict["attention_model"] = True
    torch.save({'model_state_dict': model.state_dict(),
            'optimizer_state_dict': optimizer.state_dict()}, 
	        f'model/model_Transformer_{env_name}_{algorithm}_{num_attention}_{train_datetime}.pth')

    return sorted_dict_attention_state_action, model_dict


