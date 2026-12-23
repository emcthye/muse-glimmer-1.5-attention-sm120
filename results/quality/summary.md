# Quality Check

An arm's name gives the group, then its decode kernel, then its prefill kernel. The groups `plain`, `chat` and `decode` ran with vLLM's Marlin kernel for the 4-bit linear layers, `humming` with this vLLM's default. Made by `scripts/summarize.py` from the `.json` files here.

## Document Scoring

24 documents of about 190,000 tokens. The change is the mean over the documents, with a 95% interval from the spread between documents. Lower perplexity is better.

| Arm | Scored as | Perplexity | Change from stock | Documents better than stock | Most likely token differs from stock's |
|---|---|---|---|---|---|
| plain-stock-stock | plain text | 2.1515 | | | |
| plain-stock-Q5 | plain text | 2.1503 | -0.06% ± 0.29 | 12 of 24 | 4.7% |
| plain-stock-P6 | plain text | 2.1446 | -0.32% ± 0.35 | 13 of 24 | 4.7% |
| chat-stock-stock | chat prompt | 4.4219 | | | |
| chat-stock-Q5 | chat prompt | 4.2664 | -3.52% ± 1.13 | 22 of 24 | 15.3% |
| chat-stock-P6 | chat prompt | 4.4572 | +0.80% ± 1.14 | 10 of 24 | 15.5% |
| humming-stock-stock | plain text | 2.1772 | | | |
| humming-stock-Q5 | plain text | 2.1485 | -1.32% ± 0.42 | 24 of 24 | 4.9% |
| humming-stock-P6 | plain text | 2.1774 | +0.01% ± 0.25 | 11 of 24 | 4.8% |
| humming-stock-stock | chat prompt | 4.3825 | | | |
| humming-stock-Q5 | chat prompt | 4.1213 | -5.96% ± 1.16 | 24 of 24 | 15.0% |
| humming-stock-P6 | chat prompt | 4.4361 | +1.22% ± 1.16 | 9 of 24 | 15.5% |

## Retrieval

40 questions about codes hidden in each document.

| Arm | Right answers | Mean probability of the right code |
|---|---|---|
| chat-stock-stock | 960 of 960 | 95.39% |
| chat-stock-Q5 | 959 of 960 | 95.60% |
| chat-stock-P6 | 960 of 960 | 95.50% |
| decode-A13-stock | 960 of 960 | 95.24% |
| decode-A13-Q5 | 960 of 960 | 95.51% |
| humming-stock-stock | 960 of 960 | 95.61% |
| humming-stock-Q5 | 960 of 960 | 95.78% |
| humming-stock-P6 | 960 of 960 | 95.71% |

## Images And Videos

The stock server described 15 images and videos in the `humming` group, and every arm of both groups scored those same descriptions. The change is per token of description; the interval is over the items.

| Arm | Change in negative log-likelihood |
|---|---|
| chat-stock-Q5 | -0.020 ± 0.029 |
| chat-stock-P6 | -0.007 ± 0.054 |
| humming-stock-Q5 | +0.024 ± 0.035 |
| humming-stock-P6 | -0.000 ± 0.014 |

## Do The Scores Repeat?

The stock server scored the same two documents several times, as plain text, over three server starts.

| Kernel for the 4-bit linear layers | Document | Run | Loss per token | First token whose score differs from the first run |
|---|---|---|---|---|
| Marlin | 0 | server 1, first pass | 0.73747 | none |
| Marlin | 0 | server 1, second pass | 0.73747 | none |
| Marlin | 0 | server 2, first pass | 0.73747 | none |
| Marlin | 0 | server 2, second pass | 0.73747 | none |
| Marlin | 0 | server 3, quality check | 0.73747 | none |
| Marlin | 1 | server 1, first pass | 0.76830 | none |
| Marlin | 1 | server 1, second pass | 0.76830 | none |
| Marlin | 1 | server 2, first pass | 0.76830 | none |
| Marlin | 1 | server 2, second pass | 0.76830 | none |
| Marlin | 1 | server 3, quality check | 0.76830 | none |
| Humming | 0 | server 1, first pass | 0.75336 | none |
| Humming | 0 | server 1, second pass | 0.75438 | 1281 |
| Humming | 0 | server 2 | 0.74255 | 1281 |
| Humming | 0 | server 3, quality check | 0.74779 | 1281 |
| Humming | 1 | server 1, first pass | 0.77434 | none |
| Humming | 1 | server 1, second pass | 0.78368 | 1409 |
| Humming | 1 | server 2 | 0.77604 | 1409 |
| Humming | 1 | server 3, quality check | 0.78028 | 1281 |

## Kernel Output Against The Stock Kernel, In The Server

Every 50th call was also computed by the stock kernel.

| Arm | Route | Calls compared | Largest relative L2 difference | Layer |
|---|---|---|---|---|
| plain-stock-P6 | prefill | 598 | 0.0012 | 2 |
| plain-stock-Q5 | prefill | 598 | 0.0724 | 2 |
| chat-stock-P6 | prefill | 806 | 0.0017 | 9 |
| chat-stock-Q5 | prefill | 806 | 0.0701 | 2 |
| decode-A13-Q5 | prefill | 793 | 0.0705 | 2 |
| decode-A13-Q5 | decode | 897 | 0.0035 | 11 |
| decode-A13-stock | decode | 897 | 0.0035 | 4 |
| humming-stock-P6 | prefill | 1391 | 0.0017 | 9 |
| humming-stock-Q5 | prefill | 1391 | 0.0726 | 2 |
