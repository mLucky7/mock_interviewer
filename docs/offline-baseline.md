# Offline pilot baseline

On 11 December 2026 in India, the Windows pilot completed **84 of 84** synthetic sessions. Each of the 28 scripted scenarios ran three times through the real API with the local simulation. The independent browser journey also passed, including replay after a lost response, PDF download and deletion. The Python suite passed 112 tests.

| Measurement | Result |
| --- | ---: |
| Attempts with errors | 0 |
| Transcript, report or PDF integrity failures | 0 |
| Client time per submitted turn, p50 / p95 | 17.39 / 21.82 ms |
| Local adapter first response, p50 / p95 | 0.035 / 0.103 ms |
| Provider cost across 222 local generation events | USD 0.00 |
| Agreement on final practice labels and rubric scores across repetitions | 100% |
| Automated context score | 0.774 / 1 |

The context checks gave the lowest scores to help requests (0.417) and expressions of nervousness (0.500). The simulator can acknowledge these appropriately while missing details of the preceding answer. The score uses scripted word and behavior checks. It gives a concrete set of weak cases for comparing hosted interviewers.

Offline token counts are word-count proxies. These accelerated scripts measure workload completion and local latency. Hosted model quality, first-token latency and cost per real 30- or 60-minute interview remain open measurements.

The fixture SHA-256 for this run is `5432dad72abe2d323fa9fa59218901f8962059d4c064a9364fcd116e2ff029d5`. Run `python scripts/verify.py` in the configured checkout to generate the full Markdown and JSON summaries. [Benchmark methodology](../benchmark/README.md)
