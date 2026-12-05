| # | case | expected | got | pass | response |
|---|---|---|---|---|---|
| 1 | valid transaction | 200 | 200 | yes | p=0.000003, degraded=False |
| 2 | all V1-V28 missing (imputed) | 200 | 200 | yes | p=0.000001, degraded=False, imputed=28 |
| 3 | V10 explicitly null | 200 | 200 | yes | p=0.000003, degraded=False, imputed=1 |
| 4 | extreme but legal outlier V14=999 | 200 | 200 | yes | p=0.000001, degraded=False |
| 5 | huge Amount 9,999,999 | 200 | 200 | yes | p=0.000010, degraded=False |
| 6 | numeric string Amount '149.6' (coerced) | 200 | 200 | yes | p=0.000003, degraded=False |
| 7 | out-of-bounds V14=1e6 | 422 | 422 | yes | invalid_payload: body.V14 - Input should be less than or equal to 1000 |
| 8 | negative Amount | 422 | 422 | yes | invalid_payload: body.Amount - Input should be greater than or equal to 0 |
| 9 | non-numeric Amount 'abc' | 422 | 422 | yes | invalid_payload: body.Amount - Input should be a valid number, unable to parse string as a number |
| 10 | missing required Amount | 422 | 422 | yes | invalid_payload: body.Amount - Field required |
| 11 | unknown extra field | 422 | 422 | yes | invalid_payload: body.card_number - Extra inputs are not permitted |
| 12 | NaN value | 422 | 422 | yes | invalid_payload: body.V1 - Input should be a finite number |
| 13 | Infinity value | 422 | 422 | yes | invalid_payload: body.V2 - Input should be a finite number |
| 14 | empty JSON object | 422 | 422 | yes | invalid_payload: body.transaction_id - Field required |
| 15 | body is not JSON | 422 | 422 | yes | invalid_payload: body.0 - JSON decode error |
| 16 | bad transaction_id chars | 422 | 422 | yes | invalid_payload: body.transaction_id - String should match pattern '^[A-Za-z0-9_\-:.]+$' |
| 17 | empty batch | 422 | 422 | yes | invalid_payload: body.transactions - List should have at least 1 item after validation, not 0 |
| 18 | batch of 1001 (over limit) | 422 | 422 | yes | invalid_payload: body.transactions - List should have at most 1000 items after validation, not 1001 |
| 19 | batch with one bad record | 422 | 422 | yes | invalid_payload: body.transactions.1.Amount - Input should be greater than or equal to 0 |
| 20 | primary model raises (fault injected) | 200 | 200 | yes | p=0.061132, degraded=True |
| 21 | /health after one model failure | 200 | 200 | yes | status=ok |
| 22 | model and fallback both down | 503 | 503 | yes | {"error": "scoring_unavailable", "detail": "model and fallback both unavailable"} |
