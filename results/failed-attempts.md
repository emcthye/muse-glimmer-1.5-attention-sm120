# Attempts That Brought No Gain

Each of these steps ended with the kernel it started from. The figures are notes from the development sessions. They were not measured again for the final bench, and the raw profiles of the rejected versions were not kept. Times are per call on layer 6: decode at 6 tokens per user, prefill at 188,416 keys, with the clock locked at 2,250 MHz.

| Step | Started from | What was tried | What was measured |
|---|---|---|---|
| A10 | A9 | Reorder the two groups of warps, so that one multiplies while the other unpacks | A page took 4,517 cycles instead of 4,422. One warp per scheduler already issues a multiply every 17.5 cycles; two warps reach 17.7 |
| A11 | A9 | Hand pages over without the block-wide barrier, with one scheme for every number of draft tokens | 2.7% faster at 6 tokens per user, slower at 4. Other ways to wait at 4 tokens cost 6% to 98%. A12 keeps the scheme only where it helps |
| A13, first form | A12 | Run the softmax of one block under the next block's multiply | 4% to 16% slower. It needs about 24 more registers than the 254 in use, so values spill to memory |
| P3 | P2 | Let the warps drift apart instead of moving together | 3% to 8% slower. Each warp uses all 255 registers, so only two fit on a scheduler. One warp alone issues a multiply every 27 cycles, two every 17 |
| Q6 | Q5 | Issue the next multiplies while the softmax runs, in the same warp | 1,274 cycles interleaved, 1,270 one after the other. Values also spilled to memory |
| Q7 | Q5 | Jump over the rescale code when no row needs it | 23% fewer instructions executed. A page took 6,366 cycles instead of 6,365 |

A3 is missing from the results for another reason: it fetched and unpacked the next page during the multiply, but it read a copy of the cache in another layout. A4 is the same kernel reading the server's pages in place. P4 does the same for P2.
