# Noise Structure Determines Recovery: Contact-Informed Regrasping under Persistent Perception Bias

> [!WARNING]
> **Out of date.** This report and the figures in `docs/plots/` were made before the code was frozen at tag
> `bench-v1` (equal retry limit for every strategy, contact + rotate added). Its numbers do not match the
> final runs. Use `analysis/analyze.py` and `results/figures/`, `results/tables/` instead.

> [!NOTE]
> **Experiment Scope:** **1,150 seeded, paired pick-and-place trials** (23 conditions × 5 seeds × 10 trials) executed in **NVIDIA Isaac Sim 5.1** with **ROS 2 Humble**, **MoveIt 2**, and **`ros2_control`** on the **xArm 6** manipulator.

---

## 1. Executive Summary

We built a seeded, paired perturbation benchmark for ROS 2 / MoveIt 2 manipulation in Isaac Sim 5.1 and evaluated **which recovery mechanism helps under which perception noise structure**:

1. **Part I — Independent i.i.d. jitter (averaging suffices):** At `2 cm` i.i.d. noise, open-loop 4-sample averaging alone (`iid2cm_filter_only`) jumps from **70.0% → 94.0%** (`+24.0%`, $p_{\text{holm}} = 0.001465$); adding retries reaches **100.0%** (`+6.0%`, $p_{\text{holm}} = 0.25$). At `3 cm`, averaging alone accounts for **`+44.0%`** (**40.0% → 84.0%**, $p_{\text{holm}} = 0.000003$), while retries recover the remaining tail to **98.0%**.
2. **Part II — Persistent trial bias (physical search & contact sensing):** When perception error is a persistent per-trial bias, re-observing repeats the same mistake (`74.0%` at `2 cm`, `52.0%` at `3 cm`, `16.0%` at `5 cm`). **Contact-informed search** — distinguishing `drive_joint ≈ 0.0` (finger on top of block → shift `±0.04 m` along the closing axis) from `drive_joint ≈ 0.85` (empty close → `2–4–6 cm` expanding ring) — achieves **98.0% at 2 cm**, **68.0% at 3 cm**, and **52.0% at 5 cm**.
   - **Pairwise framing:** Contact-informed search is **consistently better than re-observing** (`+24.0%` at `2 cm`, $p_{\text{holm}} = 0.0039$; `+36.0%` at `5 cm`, $p_{\text{holm}} = 0.000069$). Against blind expanding rings, it ties at `3 cm` (`68.0%` vs. `68.0%`, $p_{\text{holm}} = 1.0$) and outperforms expanding search at `5 cm` (**52.0% vs. 32.0%**, `+20.0%` `[+0.7, +37.3]`, $p_{\text{holm}} = 0.0381$) while cutting block nudges nearly in half (`28%` vs. `48%`).
3. **Why 3–5 cm plateaus (and how to extend it):** Stratifying by bias angle relative to the gripper's closing axis explains the plateau: when bias aligns with the closing axis (`< 30°`), contact-informed recovery reaches **94% at 3 cm** and **75% at 5 cm**; when bias points across the closing axis (`> 60°`), the finger misses completely (`0.85`), falling back to rings (`54%` at `3 cm`, `31%` at `5 cm`).

---

## 2. System Architecture & Simulation Engineering

The software stack lives in `ur_thesis_control` ([setup.py](file:///home/mohamed/thesis_ws/src/ur_thesis_control/setup.py)) and connects Isaac Sim 5.1 to MoveIt 2 via `topic_based_ros2_control/TopicBasedSystem`:

```mermaid
flowchart LR
    IS["Isaac Sim 5.1 (xarm6_v3.usd)"] -->|"/joint_states, /tf, /clock"| ROS["ros2_control + MoveIt 2"]
    IS -->|"/set_entity_state"| BM["benchmark.py"]
    BM -->|"PickPlace / Ablation Strategies"| ROS
    ROS -->|"/robot_joint_commands"| IS
    BM -->|"27-col CSV"| AN["analyze_results.py"]
```

- **Merged `<ros2_control>` blocks ([xarm6_isaac.launch.py](file:///home/mohamed/thesis_ws/src/ur_thesis_control/launch/xarm6_isaac.launch.py)):** Merged arm and gripper `<ros2_control>` blocks into one so `TopicBasedSystem` does not overwrite `drive_joint` on `/robot_joint_commands`, and sanitized `/` in block names.
- **Gripper JTC & PhysX tuning:** Enabled `open_loop_control: True` with 2-point trajectories and tuned `drive_joint` in `xarm6_v3.usd` (`stiffness=5.0`, `damping=0.5`, `maxForce=1.5`). Gripper settles at `~0.52` on the 4 cm cube (`0.0` open, `0.85` fully closed).
- **Environment isolation (`isaacsim_ros.sh`):** Stripped system ROS Humble (Python 3.10) variables before launching Isaac Sim (Python 3.11) so `isaacsim.ros2.sim_control` (`/set_entity_state`) loads cleanly.

---

## 3. Part I — Independent I.I.D. Jitter: Averaging vs. Retries (550 Trials)

| Condition | Success (95% Wilson CI) | `<=30s` | Err Succ (mm) Med [IQR] | Err Fail (mm) Med [IQR] | Dur All (s) Med [IQR] | Failures |
|---|---|---|---|---|---|---|
| `nominal` | **50/50 (100.0% `[92.9, 100.0]`)** | `100.0%` | `2.5 [1.9-3.1]` | — | `18.0 [17.7-18.2]` | — |
| `noise_1cm` | **50/50 (100.0% `[92.9, 100.0]`)** | `100.0%` | `8.4 [3.5-13.0]` | — | `18.0 [17.6-18.2]` | — |
| `noise_2cm` (1-Sample) | **35/50 (70.0% `[56.2, 80.9]`)** | `70.0%` | `11.0 [5.6-17.2]` | `282.9 [223.7-342.4]` | `17.8 [17.3-18.2]` | `grasp:11, off_target:4` |
| `iid2cm_filter_only` (4-Avg) | **47/50 (94.0% `[83.8, 97.9]`)** | `94.0%` | `8.3 [3.9-12.5]` | `271.7 [240.1-387.5]` | `18.3 [17.8-18.5]` | `grasp:3` |
| `adaptive_noise_2cm` (Avg+Retry) | **50/50 (100.0% `[92.9, 100.0]`)** | `98.0%` | `8.0 [4.4-11.9]` | — | `18.1 [17.8-18.3]` | — |
| `noise_3cm` (1-Sample) | **20/50 (40.0% `[27.6, 53.8]`)** | `40.0%` | `8.4 [3.8-16.1]` | `276.8 [237.2-340.2]` | `17.3 [10.6-18.0]` | `grasp:21, off_target:9` |
| `iid3cm_filter_only` (4-Avg) | **42/50 (84.0% `[71.5, 91.7]`)** | `84.0%` | `9.7 [5.7-18.2]` | `299.1 [245.6-339.1]` | `18.1 [17.6-18.6]` | `grasp:7, off_target:1` |
| `adaptive_noise_3cm` (Avg+Retry) | **49/50 (98.0% `[89.5, 99.6]`)** | `92.0%` | `10.0 [6.0-17.2]` | `10.8 [10.8-10.8]` | `18.1 [17.7-18.6]` | `lower:1` |
| `delay_500ms` *(action-start)* | **50/50 (100.0% `[92.9, 100.0]`)** | `100.0%` | `2.7 [2.0-3.2]` | — | `22.5 [22.1-22.7]` | — |
| `noise_2cm_delay_500ms` (Base) | **36/50 (72.0% `[58.3, 82.5]`)** | `72.0%` | `10.9 [5.4-17.5]` | `288.5 [246.9-345.8]` | `22.1 [21.7-22.5]` | `grasp:11, off_target:3` |
| `adaptive_noise_2cm_delay_500ms` | **50/50 (100.0% `[92.9, 100.0]`)** | `94.0%` | `8.8 [4.1-12.1]` | — | `22.5 [22.2-22.8]` | — |

*(Note: `command_delay_s` injects an action-start wait before each command; in-flight transport delay is provided separately via [delay_relay.py](file:///home/mohamed/thesis_ws/src/ur_thesis_control/ur_thesis_control/delay_relay.py).)*

**Paired Comparisons (Holm-Bonferroni corrected McNemar, $N = 50$):**
- **2 cm i.i.d.:** `1-Sample → 4-Avg`: `RD = +24.0% [+9.1, +38.3]` (`12` rec, `0` reg, $p_{\text{holm}} = 0.001465$); `4-Avg → Avg+Retry`: `RD = +6.0% [-2.1, +16.2]` ($p_{\text{holm}} = 0.2500$); `1-Sample → Avg+Retry`: `RD = +30.0%` ($p_{\text{holm}} = 0.000305$).
- **3 cm i.i.d.:** `1-Sample → 4-Avg`: `RD = +44.0% [+25.4, +58.6]` (`22` rec, `0` reg, $p_{\text{holm}} = 0.000003$); `4-Avg → Avg+Retry`: `RD = +14.0% [+2.6, +26.6]` ($p_{\text{holm}} = 0.0781$); `1-Sample → Avg+Retry`: `RD = +58.0%` ($p_{\text{holm}} < 10^{-6}$).

![Perception noise degradation curve](plots/fig5_degradation_curve.png)

````carousel
![Success rate across Part I conditions](plots/fig1_success_rate.png)
<!-- slide -->
![Per-seed paired recovery](plots/fig4_seed_comparison.png)
<!-- slide -->
![Combined perturbation success and duration](plots/fig6_combined_perturbation.png)
````

---

## 4. Part II — Persistent-Bias Strategy Ablation (600 Trials)

| Condition | Success (95% Wilson CI) | `<=30s` | `<=60s` | Err Succ (mm) Med [IQR] | Dur All (s) Med [IQR] | Nudged > 5 mm | Failures |
|---|---|---|---|---|---|---|---|
| `bias1cm_reobserve` | **50/50 (100.0% `[92.9, 100.0]`)** | `100.0%` | `100.0%` | `8.5 [4.2-12.0]` | `18.3 [17.9-18.5]` | `0/50` | — |
| `bias1cm_expanding` | **50/50 (100.0% `[92.9, 100.0]`)** | `100.0%` | `100.0%` | `8.3 [4.0-12.6]` | `18.2 [17.9-18.5]` | `0/50` | — |
| `bias1cm_contact` | **50/50 (100.0% `[92.9, 100.0]`)** | `100.0%` | `100.0%` | `7.3 [4.4-11.5]` | `18.2 [17.9-18.4]` | `0/50` | — |
| `bias2cm_reobserve` | **37/50 (74.0% `[60.4, 84.1]`)** | `72.0%` | `74.0%` | `9.8 [4.8-17.9]` | `18.4 [18.0-61.3]` | `10/50` | `grasp:12, off_target:1` |
| `bias2cm_expanding` | **46/50 (92.0% `[81.2, 96.8]`)** | `76.0%` | `86.0%` | `16.7 [6.8-20.8]` | `18.4 [18.0-29.7]` | `10/50` | `grasp:3, off_target:1` |
| `bias2cm_contact` | **49/50 (98.0% `[89.5, 99.6]`)** | **`84.0%`** | **`96.0%`** | `15.8 [6.5-22.6]` | `18.4 [18.0-23.2]` | **`5/50`** | `grasp:1` |
| `bias3cm_reobserve` | **26/50 (52.0% `[38.5, 65.2]`)** | `40.0%` | `48.0%` | `9.9 [4.7-19.1]` | `47.6 [18.5-77.4]` | `17/50` | `grasp:21, off_target:3` |
| `bias3cm_expanding` | **34/50 (68.0% `[54.2, 79.2]`)** | `48.0%` | `58.0%` | `9.3 [5.2-20.8]` | `31.0 [18.5-77.2]` | `19/50` | `grasp:15, off_target:1` |
| `bias3cm_contact` | **34/50 (68.0% `[54.2, 79.2]`)** | `48.0%` | **`60.0%`** | `15.5 [5.9-20.8]` | **`29.3 [18.3-76.2]`** | **`13/50`** | `grasp:12, off_target:4` |
| `bias5cm_reobserve` | **8/50 (16.0% `[8.3, 28.5]`)** | `14.0%` | `16.0%` | `8.7 [3.1-15.0]` | `76.3 [74.6-79.7]` | `13/50` | `grasp:41, off_target:1` |
| `bias5cm_expanding` | **16/50 (32.0% `[20.8, 45.8]`)** | `22.0%` | `26.0%` | `14.9 [4.7-23.3]` | `76.4 [38.9-79.7]` | `24/50` | `grasp:33, descend:1` |
| `bias5cm_contact` | **26/50 (52.0% `[38.5, 65.2]`)** | **`30.0%`** | **`48.0%`** | `14.8 [7.3-22.4]` | **`69.3 [29.4-76.9]`** | **`14/50`** | `grasp:24` |

### All Pairwise Strategy Comparisons (Holm-Corrected McNemar, $N = 50$)

| Bias | Comparison | Risk Difference (95% CI) | Rec / Reg | $p_{\text{raw}}$ | $p_{\text{holm}}$ |
|---|---|---|---|---|---|
| `2 cm` | `reobserve → expanding` | `+18.0% [+3.2, +32.4]` | `9 / 0` | `0.003906` | `0.027344` |
| `2 cm` | `reobserve → contact` | **`+24.0% [+10.8, +37.7]`** | `12 / 0` | `0.000488` | **`0.003906`** |
| `2 cm` | `expanding → contact` | `+6.0% [-3.8, +17.0]` | `3 / 0` | `0.250000` | `0.500000` |
| `3 cm` | `reobserve → expanding` | `+16.0% [-3.1, +33.6]` | `10 / 2` | `0.038574` | `0.154297` |
| `3 cm` | `reobserve → contact` | `+16.0% [-3.1, +33.6]` | `11 / 3` | `0.057373` | `0.172119` |
| `3 cm` | `expanding → contact` | `+0.0% [-17.8, +17.8]` | `3 / 3` | `1.000000` | `1.000000` |
| `5 cm` | `reobserve → expanding` | `+16.0% [-0.8, +31.8]` | `8 / 0` | `0.007812` | `0.039062` |
| `5 cm` | `reobserve → contact` | **`+36.0% [+17.6, +51.3]`** | `18 / 0` | `0.000008` | **`0.000069`** |
| `5 cm` | `expanding → contact` | **`+20.0% [+0.7, +37.3]`** | `11 / 1` | `0.006348` | **`0.038086`** |

![Persistent-bias strategy ablation curve](plots/fig7_bias_strategy_curve.png)

````carousel
![Time-budgeted success and block nudge rates](plots/fig8_time_budget_and_nudge.png)
<!-- slide -->
![Contact-informed success vs. bias angle relative to closing axis](plots/fig9_bias_angle.png)
````

---

## 5. Key Conclusions

| Noise Structure | Effective Recovery Mechanism | Empirical Evidence |
|---|---|---|
| **Independent per-frame jitter (`iid`)** | Multi-sample averaging | Averaging 4 frames captures `+24%` (`70% → 94%`) at 2 cm and `+44%` (`40% → 84%`) at 3 cm without physical retries |
| **Persistent static bias (`bias_jitter`)** | **Contact-informed spatial search** | Consistently outperforms `reobserve` (`+24%` at 2 cm, `+36%` at 5 cm); outperforms `expanding` at 5 cm (`+20%`, $p_{\text{holm}} = 0.038$) with `42%` fewer nudges; bias-angle stratification (`fig9`) motivates a 90°-rotated orthogonal probe as the natural next extension |
