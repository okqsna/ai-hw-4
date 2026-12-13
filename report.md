---
title: Homework 4 -- Ukrainian School Math with Small LLMs
author: Oksana Moskviak
course: Artificial Intelligence · UCU
date: 2026-13-12
---

## Introduction
In this homework, I explored methods for making a small open LLMs `Gemma-3-4B-it` and `MamayLM-Gemma-3-4B-IT v1.0` solve Ukrainian 5th-grade math problems. The problems cover 29 skills, including arithmetic with natural numbers, decimals, and fractions, divisibility, GCD and others.

## EDA
I checked overall data quality, including skill coverage, statement length, and answer formats. I found no missing values, blank rows, or duplicated training rows. I also found no shared IDs or matching statements between the training and test sets, even after normalizing case and whitespace.

![Tasks](images/skills.png)

Skill coverage is uneven, so for later training I used skill-based stratification when creating the validation split to preserve their proportions. Statements are short, 8.26 words on average, with a max of 28 words. Answers are mostly integers (89.52%), with only 8.91% of decimals and 1.57% of fractions. 

# Method
## Inference and prompting
For this task, I tested the Gemma and MamayLM models with 3 prompting strategies (all evaluated on the same validation split, stratified by skill, using the same seed).

With zero-shot prompting, the models performed poorly, with Gemma at 62.75% accuracy and Mamay at 66.01%. Models struggled with almost all problems, especially those requiring more steps to solve and those involving decimals, some tasks were not solved correctly at all.
Another approach that I have tried was few-shot chain-of-thought prompting.  I provided 3 training problems from different skills with short solutions that I wrote. I used the same examples for both models. This significantly improved Gemma’s accuracy to 88.89% and Mamay’s to 84.64%.
Then, I have tried plan-then-solve prompting, where I asked the models to make a plan before solving the problem. This approach is "something in the middle" of 2 others. Gemma achieved 87.58%, Mamay reached 74.18%. Mamay also produced 43 responses from which the answer could not be extracted, which shows that output formatting affected its results.

Gemma with few-shot chain-of-thought achieved the highest validation accuracy, I used it as the best prompting baseline and as the foundation for fine-tuning.

## QLoRa SFT 

I fine-tuned Gemma using QLoRA and supervised fine-tuning. SFT teaches the model to produce solutions by training it on problem–solution examples. The main idea of QLoRA is to reduce memory use by keeping the base model quantized and frozen while training small additional LoRA adapters.
To prepare the training examples, I used the open model Qwen3-4B to generate solutions and checked their final answers against the references. It achieved 96.07% accuracy on the training. For further experiments, I kept only responses with correct final answers. 
I added adapters to Gemma’s attention and MLP modules using rank 16, which balanced adaptation capacity and memory usage, with alpha 32. I used no dropout to preserve learning capacity in the small adapters. Only 0.69% of the model’s parameters were trained. I chose a learning rate of 1e-4 for adapter training, and gradient accumulation provided an effective batch size of 4 within GPU memory limits. The maximum sequence length of 1,024 tokens allowed both the problem and its solution to be generated normally. The fine-tuned model achieved 96.08% validation accuracy, compared with 88.89% for the best prompting approach, an improvement of 7.19%. On the public leaderboard, it received a score of 0.96535, and 0.96590 on the private leaderboard. Remaining errors on the validation data involved rounding, multiplying/dividing decimals by powers of ten, working with mixed numbers, and finding the GCD.

## QLoRa SFT + DPO

After SFT, I continued training the adapter using Direct Preference Optimization (DPO). DPO learns from a correct and an incorrect response to the same problem, encouraging the model to prefer the correct solution.

I focused on the problems that showed poor performance on validation: rounding, mixed numbers, and GCD. 
For each selected training problem, I used the SFT-fine-tuned Gemma-3-4B-IT to generate 4 responses with temperature 0.7 and top-p 0.9 to introduce variation while also keeping responses focused. I then paired correct and incorrect responses to create 18 usable preference pairs. I trained DPO for 1 epoch with a low learning rate of 5e-6 to make small updates and limit overfitting. Beta 0.1 controlled how strongly the model could move away from the reference model.
Validation accuracy reached 98.04%, compared with 96.08% after SFT, an improvement of 1.96 percentage points. 6 errors remained, with no answer-format mismatches or extraction failures. The small preference dataset means further experiments would be needed to confirm the improvement’s consistency.
After DPO, the validation split reported 98.04 accuracy. But, this notebook used an incorrect validation script, so the result cannot be reliably compared with the 96.08% achieved after SFT. However, after fixing the bug :) and submitting the results to Kaggle, DPO  achieved 0.96910 on the public leaderboard and 0.96991 on the private, showing an improvement over the SFT.

## QLoRa SFT + DPO with more preference pairs

I repeated DPO with more preference data. The submission achieved 0.96910 on the public leaderboard and 0.96911 on the private. The private score decreased slightly compared with the previous DPO run. One possible explanation is that the additional data weighted certain problem types more heavily, and their proportions may differ between the public and private test subsets. This approach has a limitation: a small number of sampled responses may not include both a correct and an incorrect solution, hence some problems produce no usable preference pairs. Generating more responses increases the computational cost without guaranteeing that a suitable pair will be found.

## QLoRa SFT with synthetic data
I continued training the `Gemma-3-4B-IT` SFT adapter with extra problems for 4 difficult skills.  For this, I generated the problems, answers and explanations in Python using mathematical rules:

- Rounding: 600 problems. I sampled numbers to round to the nearest ten, hundred, thousand, or ten thousand. I included numbers just below, at and above the rounding boundary. Each explanation showed why the number should be rounded up or down.
- Mixed numbers: 600 problems. I built improper fractions from a whole part, a denominator and a remainder. The questions asked for the whole part or the fractional part. Solutions showed the division and simplified the fractional part.
- GCD: 200 problems. I generated two numbers with a shared factor. Each solution showed the steps of the Euclidean algorithm to find their GCD.
- Decimal operations: 200 problems. I generated multiplication and division by 10, 100 or 1000. Explanations showed how to move the decimal separator. Some division answers were written as simplified fractions. Exact arithmetic helped avoid numerical errors.

I checked for overlap with the original training, validation and test problems by comparing both the text and the numbers and operations. I removed 17 problems matching test examples and found no validation matches. This resulted in 1583 synthetic examples, which were mixed with the 1172 original teacher solutions to keep examples from the other skills.
I trained the SFT adapter for 1 more epoch with a learning rate of 2e-5 and an effective batch size of 4. Validation accuracy increased from 96.08% to 97.39%. The submission achieved 0.98689 on the public leaderboard and 0.98275 on the private leaderboard, outperforming both previous experiments. One reason for it is that the model saw more correct, step-by-step solutions for the types of problems it struggled with. 


## Results
The QLoRA adapter weights obtained after SFT with synthetic data are available on Hugging Face [at this link](https://huggingface.co/okqsna/gemma3-4b-targeted-sft). Detailed results for each skill are provided in the notebook for each method.

## Conclusion

> In this homework, I had a good opportunity to learn how to fine-tune LLMs and test various prompting strategies. My experiments showed that even simple approaches, such as few-shot chain-of-thought prompting, can be quite effective. Fine-tuning further improved results by adapting the model to the task. The best results came from adding correct, step-by-step solutions for the types of problems the model struggled with, again highlighting the importance of training data quality and coverage. A useful next step for me would be to combine the fine-tuned model with few-shot chain-of-thought prompting.
