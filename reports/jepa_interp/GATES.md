# Gate results

<!-- summary:begin -->
## Summary

| Gate | Result | Numbers |
|---|---|---|
| G2 Decodability | PASS | best_mode slots, layer 12, em 100.00 |

**Thesis: not decided yet**
<!-- summary:end -->

Thresholds: docs/PRD.md section 9.

## G0 Data: PASS

- 2026-12-20 13:56 UTC, commit caddc29-dirty, config 75484f997d7d, seed 0
- audited: 2000
- agree: 2000
- hashes_in_two_splits: 0
- split_sizes: {'test_D1': 3000, 'val_D1': 1000, 'test_D2': 3000, 'val_D2': 1000, 'test_D3': 3000, 'val_D3': 1000, 'test_D4': 3000, 'train': 120000}

## G2 Decodability: PASS

- 2026-12-20 15:38 UTC, commit 2dd724b, config 537b3737e560, seed 0
- T2 slots, layer 12: 100.00% EM on 3000 val examples; 100.0% on the 196 whose answer is not in train
- T1 pool, layer 12: 94.47% EM on 3000 val examples; 26.0% on the 196 whose answer is not in train
- selected: slots, layer 12. Only T2 passes, so by PRD section 7 the claim narrows to non-autoregressive embedding prediction. Training commit: a889a84 config 537b3737e560 seed 0
