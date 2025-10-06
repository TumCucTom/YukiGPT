import torch
import torch.nn as nn
from torch.nn import functional as F

# Hyperparameters -------------
batch_size = 32
context_size = 8 # maximum context length for predictions (but not minimum!)
max_iters = 10000
learning_rate = 1e-3
device = 'cuda' if torch.cuda.is_available() else 'cpu'
eval_interval = 100
eval_iters = 200
# -----------------------------

# Get the Dataset
with open('datasets/tiny-shakespeare/input.txt', 'r', encoding='utf-8') as f:
    text = f.read()

# here are all the unique characters that occur in this text
chars = sorted(list(set(text)))
vocab_size = len(chars)

# create a mapping from characters to integers
# This is a character level tokeniser
stoi = { ch:i for i,ch in enumerate(chars) }
itos = { i:ch for i,ch in enumerate(chars) }
encode = lambda s: [stoi[c] for c in s] # encoder: take a string, output a list of integers
decode = lambda l: ''.join([itos[i] for i in l]) # decoder: take a list of integers, output a string

# Encode the dataset and convert it to a tensor
data = torch.tensor(encode(text), dtype=torch.long)

# 90/10 split for training and validation
n = int(0.9*len(data))
train_data = data[:n]
val_data = data[n:]

@torch.no_grad() # we're not computing gradients (memory saving)
def estimate_loss():
    out = {}

    # set model to evaluation mode
    model.eval()
    for split in ['train', 'val']:

        # compute a low noise loss estimate
        losses = torch.zeros(eval_iters)
        for k in range(eval_iters):
            X, Y = get_batch(split)
            logits, loss = model(X, Y)
            losses[k] = loss.item()
        out[split] = losses.mean()

    # set model back to training mode
    model.train()
    return out

def get_batch(split):
    # generate a small batch of data of inputs x and targets y
    data = train_data if split == 'train' else val_data

    # batch size number of random indices from the dataset
    ix = torch.randint(len(data) - context_size, (batch_size,))

    # inputs and targets 
    # stacked into tensors (of size batch_size x context_size)
    x = torch.stack([data[i:i+context_size] for i in ix])
    y = torch.stack([data[i+1:i+context_size+1] for i in ix])

    # move to device
    x, y = x.to(device), y.to(device)

    return x, y

# Define the model
class BigramLanguageModel(nn.Module):

    def __init__(self):
        super().__init__()
        # each token directly reads off the logits for the next token from a lookup table
        self.token_embedding_table = nn.Embedding(vocab_size, vocab_size)

    def forward(self, idx, targets=None):

        # idx and targets are both (B,T) tensor of integers
        logits = self.token_embedding_table(idx) # (B,T,C)

        # if targets is not provided, we are generating
        if targets is None:
            loss = None
        else:
            # C needs to be second dimension for cross entropy
            # as per https://docs.pytorch.org/docs/stable/generated/torch.nn.CrossEntropyLoss.html
            B, T, C = logits.shape
            logits = logits.view(B*T, C)
            targets = targets.view(B*T)
            loss = F.cross_entropy(logits, targets)

        return logits, loss

    def generate(self, idx, max_new_tokens):
        # idx is (B, T) array of indices in the current context
        for _ in range(max_new_tokens):
            # get the predictions, ignoring loss
            logits, _ = self(idx)

            # focus only on the last time step
            logits = logits[:, -1, :] # becomes (B, C)

            # apply softmax to get probabilities
            probs = F.softmax(logits, dim=-1) # (B, C)

            # sample from the distribution
            idx_next = torch.multinomial(probs, num_samples=1) # (B, 1)

            # append sampled index to the running sequence
            idx = torch.cat((idx, idx_next), dim=1) # (B, T+1)
        return idx

# Start training
# Create model and move to device
model = BigramLanguageModel()
model.to(device)

# set optimiser, batch size and context size
optim = torch.optim.AdamW(model.parameters(), lr=learning_rate)

# train
for step in range(max_iters):
    # at every interval evaluate the loss on train and val sets
    if step % eval_interval == 0:
        losses = estimate_loss()
        print(f"step {step}: train loss {losses['train']:.4f}, val loss {losses['val']:.4f}")

    # sample a batch of data
    xb, yb = get_batch('train')

    # evaluate the loss
    logits, loss = model(xb, yb)
    optim.zero_grad(set_to_none=True)
    loss.backward()
    optim.step()

# Generate starting from a newline (0)
context = torch.zeros((1, 1), dtype=torch.long, device=device)

# Convert to a simple python list
# Decode and print
print(decode(model.generate(context, max_new_tokens=500)[0].tolist()))
