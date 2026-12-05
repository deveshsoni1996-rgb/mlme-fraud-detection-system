## /predict (single transaction)

| concurrency | n | p50 ms | p95 ms | p99 ms | max ms | req/s | error rate |
|---|---|---|---|---|---|---|---|
| 1 | 1000 | 11.614 | 15.778 | 19.538 | 73.875 | 82.7 | 0.0 |
| 8 | 1000 | 53.011 | 80.01 | 104.62 | 127.128 | 143.5 | 0.0 |
| 32 | 1000 | 211.127 | 728.348 | 1094.183 | 1515.842 | 112.3 | 0.0 |

## /predict/batch

| batch size | p50 ms | p95 ms | p99 ms | records/s (at p50) |
|---|---|---|---|---|
| 1 | 9.896 | 12.695 | 13.539 | 101.1 |
| 100 | 26.03 | 28.578 | 29.307 | 3841.7 |
| 1000 | 150.681 | 172.648 | 183.969 | 6636.5 |

## In-process model call (no HTTP)

p50 2.198 ms, p95 3.105 ms, p99 3.917 ms (n=1000)

## Batch CLI

42559 rows in 3.223 s -> 13206.3 records/s

Machine: Windows AMD64, 16 CPUs, Python 3.14.4
