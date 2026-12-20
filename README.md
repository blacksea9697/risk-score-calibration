# Risk Score Calibration

We study how calibrating risk scores affects the timing of re-identification alerts and the rate of false alarms. We compare four scoring methods using 150 synthetic conversations.

[KCC 2026](https://sites.google.com/dgu.ac.kr/plass/publications) · [IPP baseline](https://doi.org/10.3390/app16083680) · [Synthetic data](examples/)

## Demo

```bash
python -X utf8 demo.py
```

For a turn-by-turn view, add `--dialogue D005 --all-turns`.

<details>
<summary>Run tests (Python 3.13)</summary>

```bash
python -X utf8 -m unittest discover -s tests
```

</details>
