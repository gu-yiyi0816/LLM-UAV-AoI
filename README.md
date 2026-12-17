# Observation-Preserving Semantic Guidance for AoI Control in Cloud-Assisted Multi-UAV Crowdsensing

This repository contains the source code, the data, and the recorded results of the paper with this title.

A fleet of UAVs collects sensing packets from points of interest (PoIs) and keeps the age of information (AoI) below a
threshold. A large language model in the cloud translates the mission description once per mission into a semantic
profile of six weights. An onboard encoder maps this profile and the local observation of a UAV to a guidance vector,
which consists of a summary of the target PoI and a prior over the feasible movements. The guidance vector is an input
of a Transformer-based deep reinforcement learning (DRL) policy. In addition, the prior biases the movement logits and
regularizes the training, with a weight that fades out as the training progresses. The generation times of the packets
drive the AoI and the metrics of the simulation and remain hidden from the policy.

![Trajectories and service states in the three sensing regions](figures/trajectories.png)

## Installation

The code runs on Python 3.9 to 3.11 without a GPU. The results of the paper were produced with Python 3.10, PyTorch 2.8,
and Ubuntu 22.04.

```bash
git clone https://github.com/gu-yiyi0816/LLM-UAV-AoI.git
cd LLM-UAV-AoI
pip install -r requirements.txt
```

All commands below are run in the root folder of the repository. Two optional scripts need one more package each, namely
`mlx-lm` for `scripts/generate_profile.py` (Apple silicon) and `pandas` for `scripts/prepare_porto.py`.

## Figures and tables of the paper

The folder `results/paper` holds the results behind the simulation figures and tables. They are drawn and printed by

```bash
python scripts/plot_figures.py      # Figs. 4 to 8
python scripts/print_tables.py      # Tables III to V
```

The folder `figures` receives Figs. 4 to 8 under the names `convergence`, `fleet`, `threshold`, `packet`, and
`trajectories`. Fig. 3 shows the prompt in `profiles/prompt.txt` and the default profile in `profiles/llm_output.txt`.

## Evaluation of the trained policies

The results above can be computed again from the 126 trained policies of the
[release](https://github.com/gu-yiyi0816/LLM-UAV-AoI/releases/tag/v1.0). The script prints every metric next to the
recorded value of the paper, and `--jobs` sets the number of parallel processes.

```bash
python scripts/download_policies.py all
python scripts/evaluate.py fleet --jobs 8          # Fig. 5, fleet size U
python scripts/evaluate.py threshold --jobs 8      # Fig. 6, AoI threshold
python scripts/evaluate.py packet --jobs 8         # Fig. 7, packet size
python scripts/evaluate.py profiles --jobs 8       # Table III, semantic profiles
python scripts/evaluate.py regions --jobs 8        # Table IV, sensing regions
python scripts/record_trajectories.py              # Fig. 8
python scripts/compare_results.py
python scripts/plot_figures.py fleet threshold packet trajectories --results results/reproduced
python scripts/print_tables.py --results results/reproduced
```

Every scheme is evaluated on the same 32 test sequences of packet arrivals. The learned schemes are averaged over three
training runs, and the two schemes that sample their movements without learning, ES-Priority and Random, over ten
repetitions. A part of an experiment is selected by `--schemes` and `--regions`, and the reference schemes
`es_priority`, `cluster_rr`, `max_aoi`, `bd_greedy`, and `random` need no download.

The workflow [Reproduce the results](https://github.com/gu-yiyi0816/LLM-UAV-AoI/actions/workflows/reproduce.yml)
carries out this evaluation on the servers of GitHub and compares the outcome with the recorded results. Its run of
December 16, 2026 reproduced all 563 results to four decimals.

## Computation time

Table V lists the computation time of one decision of every scheme on a single core. It is measured by

```bash
python scripts/download_policies.py regions
python scripts/measure_time.py
```

The workflow [Measure the decision time](https://github.com/gu-yiyi0816/LLM-UAV-AoI/actions/workflows/decision_time.yml)
repeats this measurement on five servers of GitHub. Table V is measured on the server configuration of the paper, which
provides 96 cores of an AMD EPYC 9T95 processor and Ubuntu 22.04. The file `results/paper/decision_time.csv` records three
repetitions, and the table gives their mean. One decision of the proposed scheme takes about 1.05 ms on this server and 1.3
to 2.5 ms on the processors of GitHub. The inference time of the language model in the last row of the table was measured
with llama.cpp on eight cores of the same server configuration.

## Training

```bash
python scripts/train.py llm_guided_drl beijing --num-uavs 3 --seed 2026
python scripts/train.py transformer_drl beijing --num-uavs 3 --seed 2026
```

The first argument names a configuration file in `configs/`, and the second one is `beijing`, `san_francisco`, or
`porto`. One training run occupies ten CPU cores by default (see `--workers`, `--worker-cpus`, and `--learner-cpus`).
The folder `runs/` receives the policy with the lowest validation cost, its settings, and the validation curve. The
workers collect their experience asynchronously, which makes two runs with the same seed similar but different. After
the training of all runs, `python scripts/plot_figures.py convergence --curves runs` draws Fig. 4, and the evaluation
above uses the new policies with the option `--policies runs`.

## Semantic profiles

| File | Content |
|---|---|
| `profiles/prompt.txt` | Exact user prompt of the paper |
| `profiles/llm_output.txt` | Answer of Qwen2.5-7B-Instruct with 4-bit weights and greedy decoding |
| `profiles/semantic_profiles.json` | The five validated profiles of this answer, of which the paper uses `default` |
| `profiles/reference_profiles.json` | Uniform, random, shuffled, and numerically optimized profiles |

The system message is "Return exactly one JSON object for a machine parser. Do not use Markdown and do not add
commentary." `python scripts/generate_profile.py` queries the language model, and
`python scripts/search_profile.py --jobs 8` repeats the search for the numerically optimized profile, which is also the
profile of ES-Priority.

## Structure

| Path | Content |
|---|---|
| `uav_aoi/environment.py` | Crowdsensing environment: packet arrivals, channel, FIFO collection, AoI, observations, metrics |
| `uav_aoi/regions.py` | Sensing regions and their PoI data |
| `uav_aoi/guidance.py` | Profile validator and onboard guidance encoder |
| `uav_aoi/network.py`, `uav_aoi/transformer.py` | Policy network with the gated Transformer-XL and the semantic bias |
| `uav_aoi/learner.py`, `uav_aoi/exploration.py`, `uav_aoi/training.py` | V-trace learner with the guidance loss, exploration signals, distributed training |
| `uav_aoi/baselines.py` | ES-Priority, Cluster-RR, Max-AoI, BD-Greedy, and Random |
| `uav_aoi/policies.py`, `uav_aoi/experiments.py` | Evaluation of trained policies, settings of the experiments |
| `configs/` | Parameters of the learned schemes |
| `data/` | PoI positions, priority weights, and arrival traces of the three regions |
| `scripts/` | Commands of this page |

The symbols of the paper are given in `uav_aoi/settings.py` next to the parameters.

## Data

- **Beijing and San Francisco:** PoI data of the release of
  [DRL-UCS-AoI-Threshold](https://github.com/BIT-MCS/DRL-UCS-AoI-Threshold), which are based on the
  [T-Drive](https://doi.org/10.1145/1869790.1869807) and [EPFL mobility](https://doi.org/10.15783/C7J010) data sets.
- **Porto:** built by `scripts/prepare_porto.py` from the
  [Taxi Service Trajectory data set](https://doi.org/10.24432/C55W25) of the ECML PKDD 2015 challenge (CC BY 4.0).

## License and acknowledgments

This repository is released under the [GNU General Public License v3.0](LICENSE). The environment, the gated
Transformer-XL, the exploration signals, and the learner were derived in 2026 from
[DRL-UCS-AoI-Threshold](https://github.com/BIT-MCS/DRL-UCS-AoI-Threshold) (GPL-3.0), the code release of H. Wang,
C. H. Liu, H. Yang, G. Wang, and K. K. Leung, "Ensuring Threshold AoI for UAV-Assisted Mobile Crowdsensing by
Multi-Agent Deep Reinforcement Learning With Transformer," IEEE/ACM Transactions on Networking, vol. 32, no. 1,
pp. 566-581, 2024, which is based on the framework [adeptRL](https://github.com/heronsystems/adeptRL) (GPL-3.0). We
thank the authors for sharing their code and data.
