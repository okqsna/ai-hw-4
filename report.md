---
title: Homework 4 -- Your Title Here
author: Oksana Moskviak
course: Artificial Intelligence · UCU
date: 2026-13-12
---

## Introduction
In this homework, we explored methods for making a small open LLM solve Ukrainian 5th-grade math problems. The problems cover 29 skills, including arithmetic with natural numbers, decimals, and fractions, divisibility, GCD and others.

## EDA
I checked overall data quality, including skill coverage, statement length, and answer formats. I found no missing values, blank rows, or duplicated training rows. I also found no shared IDs or matching statements between the training and test sets, even after normalizing case and whitespace.

Skill coverage is uneven, so for later training I used skill-based stratification when creating the validation split to preserve their proportions. Statements are short, 8.26 words on average, with a max of 28 words. Answers are mostly integers (89.52%), with only 8.91% of decimals and 1.57% of fractions. 

## Method

Inline math works with single dollars: $f(x) = \sigma(Wx + b)$. Display math uses double dollars:

$$
\mathcal{L}(\theta) = -\frac{1}{N}\sum_{i=1}^{N} y_i \log \hat{y}_i
$$

Code blocks are highlighted:

```python
def accuracy(y_true, y_pred):
    return (y_true == y_pred).mean()
```

## Results

| Model    | Accuracy | F1   |
|----------|----------|------|
| Baseline | 0.71     | 0.68 |
| Ours     | 0.84     | 0.82 |

Images go into the `images/` folder:

<!-- ![Training loss](images/loss.png) -->

## Conclusion

> Summarize your findings here.
