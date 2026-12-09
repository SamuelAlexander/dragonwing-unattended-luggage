| take | alert_expected | detected | alert_t | latency_s | alerts | false_alerts | cleared_on_return | pickup |
|---|---|---|---|---|---|---|---|---|
| aboda_v1 | True | True | 58.33 | 0.33 | 1 | 0 |  |  |
| aboda_v2 | True | False |  |  | 0 | 0 |  |  |
| aboda_v3 | True | False |  |  | 0 | 0 |  |  |
| aboda_v4 | True | False |  |  | 0 | 0 |  |  |
| aboda_v5 | True | False |  |  | 0 | 0 |  |  |
| aboda_v7 | True | True | 133.23 | -6.27 | 1 | 0 |  |  |
| aboda_v8 | True | False |  |  | 0 | 0 |  |  |
| aboda_v9 | True | True | 49.82 | 0.32 | 1 | 0 |  |  |
| aboda_v10 | True | True | 58.42 | 0.42 | 1 | 0 |  |  |

```json
{
  "settings": {
    "alert_after_s": 10.0,
    "away_factor": 2.0,
    "adopt_after_s": 5.0,
    "static_s": 2.0
  },
  "abandonments_detected": "4/9",
  "latency_beyond_wait_s": {
    "median": 0.33,
    "max": 0.42
  },
  "false_alerts_total": 0,
  "false_alerts_per_min_on_no_alert_takes": null,
  "no_alert_minutes": 0.0
}
```
