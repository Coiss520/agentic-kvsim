# Trace-level data split (v0.4)

The public AgentX/Weka input is JSONL, one trace per line.  Splitting at the
request/turn level would leak the future prefix of a conversation into the
holdout.  We therefore split at the **trace** level.

## Rule

- parse every JSONL line and collect its `id`;
- reject missing/duplicate ids;
- compute `sha256("<seed>:<trace_id>")`;
- sort trace ids by that hash and put the first `N = round(total * fraction)`
  traces into holdout, with `1 <= N <= total - 1`;
- copy selected source lines **byte-for-byte** into `train.jsonl` /
  `holdout.jsonl`.

The rule is deterministic and independent of file order.  It does not use
random module state.

## Command

```powershell
python -m agentic_kvsim.cli split `
  --input data/raw/agentx_weka_sample.jsonl `
  --output-dir results/runs/agentx_sample_split `
  --holdout-fraction 0.3333333333333333 `
  --seed 2027
```

Output:

```text
train.jsonl
holdout.jsonl
split_manifest.json
```

The manifest records:

- source file name, size, SHA-256;
- seed and holdout fraction;
- total trace/request/input-token/output-token counts;
- per-split file, bytes, traces, requests, input tokens, output tokens;
- exact train/holdout trace id lists.

## Six-trace sample result

`results/agentx_weka_sample_split_manifest.json` was produced with seed 2027:

| split | traces | requests | input tokens | output tokens | bytes |
| --- | ---: | ---: | ---: | ---: | ---: |
| train | 4 | 471 | 40,283,136 | 437,634 | 3,248,693 |
| holdout | 2 | 187 | 20,538,752 | 230,023 | 1,554,042 |

Holdout trace ids:

```text
002001296e8a8c38ad9d7cc436d691afc602
0196085d85d2075a50b74cd8795ffbdcea9a
```

Tests check non-overlap, union equals the source ids, byte preservation and
reproducibility.

## Full-corpus result

The full 393-trace file was downloaded and verified:

- bytes: 568,864,747
- SHA-256:
  `e39cd2ff3eba21d4a3664be51da743ac3d2149a1933898cafc7bfeac8147eeef`
- requests: 68,266
- input tokens: 6,891,228,864
- output tokens: 58,728,807

seed=2027 with holdout=0.2:

| split | traces | requests | input tokens | outputs | bytes |
| --- | ---: | ---: | ---: | ---: | ---: |
| train | 314 | 52,730 | 5,478,588,480 | 43,978,138 | 453,179,103 |
| holdout | 79 | 15,536 | 1,412,640,384 | 14,750,669 | 115,685,644 |

Manifest: `results/agentx_weka_full_split_manifest.json`.

## Not done yet

- The split is a calibration convenience, not the organizer's hidden holdout.
- Reports must not tune on the holdout and call it unbiased validation; use a
  separate development split or nested split.
