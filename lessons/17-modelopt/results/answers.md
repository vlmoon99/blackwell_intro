## BF16

**In two sentences, why does a smaller number format make LLM inference faster?**

A smaller number format, such as using 8-bit integers instead of 32-bit floats, reduces the memory footprint and bandwidth requirements, allowing the model to process data more efficiently. This leads to faster computation and lower latency during LLM inference.

**A train leaves at 14:10 and arrives at 16:45. How many minutes is the trip? Answer with the number and one line of working.**

To find the duration of the trip in minutes:

1. Subtract the departure time from the arrival time:  
   $16:45 - 14:10$

2. Calculate the difference:  
   $16:45 - 14:10 = 2$ hours and $35$ minutes

3. Convert to minutes:  
   $2 \text{ hours} \times 60 + 35 = 120 + 35 = 155$ minutes

**Answer: 155**  
**Working:** $16:45 - 14:10 = 2\text{h }35\text{m} = 155\text{ minutes

**Write a Python one-liner that returns the squares of the even numbers in a list xs.**

You can use a one-liner with a list comprehension to return the squares of the even numbers in a list `xs`:

```python
[x**2 for x in xs if x % 2 == 0]
```

### Explanation:
- `x in xs`: Iterates over each element in the list `xs`.
- `if x % 2 == 0`: Filters to include only even numbers.
- `x**2`: Squares the even numbers.

This will return a new list containing the squares of all even numbers in `xs`.

## FP8

**In two sentences, why does a smaller number format make LLM inference faster?**

A smaller number format, such as using 8-bit integers instead of 32-bit floats, reduces the memory footprint and bandwidth requirements, allowing the model to process data more efficiently. This leads to faster computation and lower latency during LLM inference.

**A train leaves at 14:10 and arrives at 16:45. How many minutes is the trip? Answer with the number and one line of working.**

To find the duration of the trip, subtract the departure time from the arrival time:

**16:45 - 14:10**

- From 14:10 to 15:10 is **60 minutes**
- From 15:10 to 16:45 is **100 minutes**

**Total = 60 + 100 = 160 minutes**

**Answer: 160**  
**Working: 16:45 - 14:10 = 160 minutes**

**Write a Python one-liner that returns the squares of the even numbers in a list xs.**

You can use a one-liner with a list comprehension to return the squares of the even numbers in a list `xs`:

```python
[x**2 for x in xs if x % 2 == 0]
```

This will iterate through each element `x` in the list `xs`, check if it's even (`x % 2 == 0`), and if so, square it (`x**2`).

## NVFP4

**In two sentences, why does a smaller number format make LLM inference faster?**

A smaller number format reduces the memory footprint of model parameters, allowing more data to fit in cache and improving computational efficiency. This leads to faster inference speeds as the model can process information more quickly with less latency.

**A train leaves at 14:10 and arrives at 16:45. How many minutes is the trip? Answer with the number and one line of working.**

To find the duration of the trip, subtract the departure time from the arrival time:

16:45 - 14:10 = 2 hours 35 minutes = 155 minutes

**Answer: 155**

**Write a Python one-liner that returns the squares of the even numbers in a list xs.**

You can write a Python one-liner to return the squares of the even numbers in a list `xs` using list comprehension:

```python
[x**2 for x in xs if x % 2 == 0]
```

This one-liner does the following:
- Iterates through each element `x` in the list `xs`.
- Checks if `x` is even (`x % 2 == 0`).
- If even, it squares the number (`x**2`).
- Collects all such squared values into a new list.

## NVFP4-AWQ-folded

**In two sentences, why does a smaller number format make LLM inference faster?**

A smaller number format reduces the memory footprint of model weights and activations, allowing for faster data movement and computation. This leads to lower computational overhead and improved inference speed, especially on hardware optimized for compact data types.

**A train leaves at 14:10 and arrives at 16:45. How many minutes is the trip? Answer with the number and one line of working.**

To find the duration of the trip in minutes, subtract the departure time from the arrival time:

- Arrival time: 16:45  
- Departure time: 14:10  

Subtracting:  
16:45 - 14:10 = 2 hours 35 minutes  

Convert to minutes:  
2 hours = 120 minutes  
120 + 35 = 155 minutes  

**Answer: 155**

**Write a Python one-liner that returns the squares of the even numbers in a list xs.**

You can achieve this with a one-liner using a list comprehension:

```python
[s**2 for s in xs if s % 2 == 0]
```

### Explanation:
- `s**2`: squares the number.
- `for s in xs`: iterates through each element in the list `xs`.
- `if s % 2 == 0`: filters only even numbers.

This will return a list of squares of all even numbers in the list `xs`.
