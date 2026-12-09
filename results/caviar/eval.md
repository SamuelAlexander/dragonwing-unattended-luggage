| take | alert_expected | detected | alert_t | latency_s | alerts | false_alerts | cleared_on_return | pickup |
|---|---|---|---|---|---|---|---|---|
| caviar_leftbag | True | False |  |  | 0 | 0 | False | missed (labelled P1) |
| caviar_atchair | True | False |  |  | 0 | 0 | False | missed (labelled P1) |
| caviar_pickedup | False |  |  |  | 0 | 0 |  | missed (labelled P1) |
| caviar_leftbox | False |  |  |  | 0 | 0 |  |  |

```json
{
  "settings": {
    "alert_after_s": 10.0,
    "away_factor": 2.0,
    "adopt_after_s": 5.0,
    "static_s": 2.0
  },
  "abandonments_detected": "0/2",
  "latency_beyond_wait_s": null,
  "false_alerts_total": 0,
  "false_alerts_per_min_on_no_alert_takes": 0.0,
  "no_alert_minutes": 1.49
}
```
