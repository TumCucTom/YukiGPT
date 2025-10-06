'''
Exploring the mathematical trick in self-attention.
'''

'''
Attention is a communication mechanism. Can be seen as nodes in a directed graph looking at each other and aggregating information with a weighted sum from all nodes that point to them, with data-dependent weights.

There is no notion of space. Attention simply acts over a set of vectors. This is why we need to positionally encode tokens.

Each example across batch dimension is of course processed completely independently and never "talk" to each other

In an "encoder" attention block just delete the single line that does masking with tril, allowing all tokens to communicate. This block here is called a "decoder" attention block because it has triangular masking, and is usually used in autoregressive settings, like language modeling.

"self-attention" just means that the keys and values are produced from the same source as queries. In "cross-attention", the queries still get produced from x, but the keys and values come from some other, external source (e.g. an encoder module)

"Scaled" attention additional divides wei by 1/sqrt(head_size). This makes it so when input Q,K are unit variance, wei will be unit variance too and Softmax will stay diffuse and not saturate too much. Illustration below
'''

# Let's trying to capture some context
B,T,C = 4,8,2 # batch, time, channels
x = torch.randn(B,T,C)
x.shape

# We can create a bag of words by implementing an average
# We want x[b,t] = mean_{i<=t} x[b,i]
xbow = torch.zeros((B,T,C))
for b in range(B):
    for t in range(T):
        # get the previous tokens
        xprev = x[b,:t+1] # (t,C)
        # do an average over the time dimension
        xbow[b,t] = torch.mean(xprev, 0)

# we can see xbow is like a moving average over the Xs
print(x[0])
print(xbow[0])

# toy example illustrating how matrix multiplication can be used for a "weighted aggregation"

# lower triangular matrix
# this will give us sums
a = torch.tril(torch.ones(3, 3))

# this will give us weighted aggregation
a = a / torch.sum(a, 1, keepdim=True)

# random matrix
b = torch.randint(0,10,(3,2)).float()
c = a @ b
print(a)
print(b)
print(c)

# version 2: using matrix multiply for a weighted aggregation
wei = torch.tril(torch.ones(T, T))
wei = wei / wei.sum(1, keepdim=True)
xbow2 = wei @ x # (B, T, T) @ (B, T, C) ----> (B, T, C)
torch.allclose(xbow, xbow2)

# version 3: use Softmax
# we want to create a lower triangular matrix
tril = torch.tril(torch.ones(T, T))
wei = torch.zeros((T,T))
# fill the upper triangular part with -inf
# or intuitively, we want to ignore the future tokens
wei = wei.masked_fill(tril == 0, float('-inf'))
# now appplying softmax 
# gives us the exact same probabilities as the previous version
wei = F.softmax(wei, dim=-1)
xbow3 = wei @ x
torch.allclose(xbow, xbow3)

# version 4: self-attention!
B,T,C = 4,8,32 # batch, time, channels
x = torch.randn(B,T,C)

# let's see a single Head perform self-attention
head_size = 16
key = nn.Linear(C, head_size, bias=False)
query = nn.Linear(C, head_size, bias=False)
value = nn.Linear(C, head_size, bias=False)

# intuitively, this is "what i have to offer to other tokens"
k = key(x)   # (B, T, 16)

# intuitively, this is what a token might be looking for in the other tokens
q = query(x) # (B, T, 16)

# dot product gets affinities between tokens
#  (B, T, 16) @ (B, 16, T) ---> (B, T, T)
# as per the paper, we scale by 1/sqrt(head_size) 
# this avoid softmax saturation (creating hot one vectors)
wei =  q @ k.transpose(-2, -1) * head_size**-0.5

tril = torch.tril(torch.ones(T, T))
wei = wei.masked_fill(tril == 0, float('-inf'))
wei = F.softmax(wei, dim=-1)

# intuitively, this is the information that goes forward
v = value(x)
out = wei @ v

out.shape
