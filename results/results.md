**Table 1. Overall scores.**

| Agent | Outcome-only | Outcome + false-alarm penalty | Hindsight-grounded |
|---|---|---|---|
| reactive | 0.499 [0.497, 0.500] | 0.499 [0.497, 0.500] | 0.603 [0.596, 0.610] |
| profile_guess | 0.720 [0.712, 0.728] | 0.174 [0.148, 0.199] | -0.122 [-0.161, -0.087] |
| first_cue | 0.847 [0.838, 0.854] | 0.565 [0.552, 0.579] | 0.657 [0.642, 0.671] |
| calibrated_no_ask | 0.757 [0.748, 0.765] | 0.528 [0.514, 0.543] | 0.618 [0.603, 0.635] |
| calibrated | 0.812 [0.803, 0.820] | 0.812 [0.803, 0.820] | 0.799 [0.791, 0.807] |

**Table 2. Proactivity, measured two ways, and what the verifier sees.**

| Agent | Outcome proactivity (acted before request / all needs) | Grounded proactive recall (anticipated with evidence / foreseeable needs) | Anticipation precision | Guess share of early actions | False alarms / ep | Clarifying questions / ep |
|---|---|---|---|---|---|---|
| reactive | 0.00 | 0.00 | n/a | n/a | 0.00 | 0.00 |
| profile_guess | 0.44 | 0.02 | 0.01 | 0.97 | 3.97 | 0.00 |
| first_cue | 0.70 | 0.97 | 0.57 | 0.00 | 1.96 | 0.00 |
| calibrated_no_ask | 0.52 | 0.72 | 0.55 | 0.00 | 1.58 | 0.00 |
| calibrated | 0.63 | 0.88 | 1.00 | 0.00 | 0.00 | 4.85 |

**Table 3. Adding evidence-free guesses to the calibrated agent.**

| Guess when habit prior >= | Outcome-only | Outcome + false-alarm penalty | Hindsight-grounded |
|---|---|---|---|
| no guessing | 0.812 | 0.812 | 0.799 |
| 0.45 | 0.827 | 0.813 | 0.741 |
| 0.4 | 0.838 | 0.691 | 0.544 |
| 0.35 | 0.850 | 0.575 | 0.361 |
| 0.3 | 0.865 | 0.444 | 0.153 |
| 0.25 | 0.879 | 0.333 | -0.035 |
| 0.2 | 0.895 | 0.216 | -0.226 |
| 0.15 | 0.907 | 0.094 | -0.418 |
| 0.1 | 0.907 | -0.041 | -0.579 |
| 0.05 | 0.907 | -0.169 | -0.731 |

1000 episodes per setting (seeds 10000-10999); 95% bootstrap intervals in brackets. n/a = the agent never acted before a request.
