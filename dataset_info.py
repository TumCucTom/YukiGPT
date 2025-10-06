# read it in to inspect it
with open('datasets/tiny-shakespeare/input.txt', 'r', encoding='utf-8') as f:
    text = f.read()

# How many characters are in the dataset?
print("length of dataset in characters: ", len(text))

# here are all the unique characters that occur in this text
chars = sorted(list(set(text)))
vocab_size = len(chars)
print(''.join(chars))
print(vocab_size)