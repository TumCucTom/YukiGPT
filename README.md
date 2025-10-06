# YukiGPT

A decoder only version of the model outlined in [Attention is all you need](https://arxiv.org/abs/1706.03762). It does not implement the cross attention section. This is as we are generating uncoditioned text.

# What's in here?

This is implemented in [gpt.py](/gpt.py).

The [bigram file](/bigram.py) implements a simple bigram langauge model.

The [dataset_info.py](/dataset_info.py) file gives basic info on a dataset if you want to import a new one.

The [self_attention.py](/self_attention.py) file explores the trick of self attention.

# TODO

- [ ] Collect and train on F1 radio
- [ ] Implement a tokeniser
- [ ] Expand to make more like [nanoGPT](https://github.com/karpathy/nanoGPT)

# Credits

This follows [Andrej Karpathy: Let's build GPT: from scratch, in code, spelled out.](https://www.youtube.com/watch?v=kCc8FmEb1nY).