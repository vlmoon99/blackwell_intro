### Samples (24 tokens, seed 0)

- **greedy**: Once upon a time, there was a**' young man who wanted to become a great artist. He studied hard and practiced every day. But no matter how hard he'**
- **temperature 0.7**: Once upon a time, there was a**' farmer who wanted to cross a river with his animal, a sheep, a wolf, and a cabbage. The boat can'**
- **temperature 1.0**: Once upon a time, there was a**' farmer who wanted to cross a river to get to the market. The river was very wide and he needed to know how'**
- **temperature 1.5**: Once upon a time, there was a**' farmer planting cabbages to make a profit. The farmer discovered that healthy cabbages could be successfully adapted to survive'**
- **top-k 50**: Once upon a time, there was a**' farmer who wanted to cross a river to get to the market. The river was very wide and he needed to know how'**
- **top-p 0.9**: Once upon a time, there was a**' farmer who wanted to cross a river with his animal, a sheep, a wolf, and a cabbage. The boat can'**
- **min-p 0.1**: Once upon a time, there was a**' young girl named Emily who had a deep love for the ocean. She would spend hours every day on the beach, collecting'**
- **temperature 1.0 + repetition penalty 1.3**: Once upon a time, there was a**' farmer who wanted to cross a river with his animal, so he went down by the river and saw two stones in...'**

### Constrained decoding

`Question: Is Paris the capital of Germany? Answer (Yes or No):`

- free: top token ' No', P(' Yes') = 0.002, P(' No') = 0.833, the other 151,934 tokens share 0.165
- allow only ' Yes' / ' No': P(' Yes') = 0.003, P(' No') = 0.997
