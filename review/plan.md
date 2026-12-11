# Plan: L4-Based ETH Trading

## 1. Goal and Research Questions

Use wallet-attributed order data to trade ETH on Hyperliquid mainnet. The objective is **future trading profit and loss (PnL), after fees**.

At each eligible decision, choose Long, Short, or Pass, plus two continuous exit ratios:

$$
z_t=(a_t,k_t^{TP},k_t^{SL}),\qquad a_t\in\{L,S,P\},\quad k_t^{TP},k_t^{SL}\in[0,1].
$$

Long buys then sells; Short sells then buys back. Pass opens nothing and leaves existing trades unchanged.
TP and SL mean profit-taking and stop-loss; maximum holding time $H$ supplies the third exit barrier.

The five research questions concern:

1. Positive future net PnL from joint direction/exit decisions
2. Adaptive versus fixed-ratio/fixed-horizon exits
3. Incremental value of wallet-score activity
4. GRU's training/performance effect and interaction with wallet features
5. Validation-optimal holding-time/Pass penalties and persistence forward

## 2. Terms and Parameters

| Term | Meaning |
|---|---|
| L4 | Order-level data retaining wallet/address attribution. |
| BBO | Best bid $B$ (highest buy quote), best ask $A$ (lowest sell quote). |
| Spread / midpoint | $A-B$ / $(A+B)/2$. |
| Aggressive order | Executes against resting orders; pays taker fees. |
| Funding | Periodic settlement between position holders. |
| Replay | Reconstruct historical quotes and simulate trade outcomes. |
| Markout | Later midpoint movement, signed by order direction. |
| Anonymous features | Aggregate market features without wallet-score grouping. |
| GRU / MLP | Recurrent sequence network / feedforward network using flattened history. |
| $\Delta,V,H$ | Decision interval, entry USD value, maximum holding time; TBD. |
| $W$ | Movement-cap calibration lookback; TBD. |
| Development / forward | Fit/select on training + validation / assess on later untouched data. |

## 3. Trading Environment

Every fixed $\Delta$: **available history → features → direction + ratios → replay → net PnL**. Data validity, funding restrictions, and direction masks determine eligible actions.

Each eligible decision opens one batch of entry notional $V$, or chooses Pass.
ETH quantity, movement caps, exit distances, and expiry are fixed at entry. The full quantity closes at the first TP, SL, or expiry.

Independent batches may overlap; Long and Short may coexist. Capital, margin, liquidation, depth-dependent fills, extra slippage, and own impact are outside scope.
Results describe trading PnL, not achievable returns on portfolio capital.

### Execution and Costs

Long enters at ask and exits at bid; Short enters at bid and exits at ask. Both legs pay taker fees; these prices already incorporate the spread.
Barriers trigger execution at actionable quotes, including overshoot, rather than guaranteed barrier-price fills.

Let $t,u$ be entry/exit times, $q$ ETH quantity, $g$ net PnL, and $f_t,f_u$ actual fee rates:

$$
\begin{aligned} q^L&=V/A_t,\qquad q^S=V/B_t,\\
g_t^L&=q^L(B_u-A_t)-f_tV-f_uq^LB_u,\\
g_t^S&=q^S(B_t-A_u)-f_tV-f_uq^SA_u,\qquad g_t^P=0. \end{aligned}
$$

Exit fees use actual exit notional, not a reset to $V$. All models share one reference account's historical effective fee path; unknown future fees cannot enter features.
Strategy volume cannot change that path; volume-dependent fee tiers would require revising state and replay.

Funding eligibility requires $t+H+b<T_f$, with next settlement $T_f$ and execution buffer $b$ (TBD).
The buffer must cover actual execution; funding cash flows are omitted. Missing/funding-excluded decisions are ineligible, not learned Pass actions.

### Continuous Exit Distances

Stage 1 supplies favorable/adverse log-distance caps $r_{t,a}^{TP},r_{t,a}^{SL}$. TP starts at estimated fee break-even; SL starts at zero. Ratio 0 selects the minimum; 1 the cap.

With decision-time exit-fee estimate $\widehat f_{\mathrm{out},t}$ (TBD):

$$
\begin{aligned} d_{\min,t,L}^{TP}&=\log\frac{1+f_t}{1-\widehat f_{\mathrm{out},t}},\\
d_{\min,t,S}^{TP}&=\log\frac{1+\widehat f_{\mathrm{out},t}}{1-f_t},\\
d_{t,a}^{TP}&=d_{\min,t,a}^{TP}+k_t^{TP}(r_{t,a}^{TP}-d_{\min,t,a}^{TP}),\\
d_{t,a}^{SL}&=k_t^{SL}r_{t,a}^{SL}. \end{aligned}
$$

| Direction | TP trigger | SL trigger |
|---|---|---|
| Long | $B_u\ge A_t e^{d_{t,L}^{TP}}$ | $B_u\le A_t e^{-d_{t,L}^{SL}}$ |
| Short | $A_u\le B_t e^{-d_{t,S}^{TP}}$ | $A_u\ge B_t e^{d_{t,S}^{SL}}$ |

Mask (disable) $a$ if $r_{t,a}^{TP}<d_{\min,t,a}^{TP}$; equality leaves one TP distance.
Estimated fee break-even need not equal realized break-even; PnL uses actual fees. Zero SL may exit immediately due to spread; retain actual PnL, fees, and duration.

Quote availability, latency, expiry execution, tick rounding, and event/expiry ties remain TBD.

## 4. Research Stages

### Stage 0 — Market Replay

Collect snapshots, order changes/statuses, maker/taker-attributed fills, and block/event/receipt times.
Retain wallet/order/market IDs, BBO/depth, replay-quality flags, fees, and funding schedules. Reconstruct order lifecycles and merge fills from the same aggressive order where needed.

Build fixed-length flow/count, book/spread/depth, bid/ask-movement, and cost/time-to-settlement sequences. Exact features, depth levels, sampling frequency, and lookback remain TBD.

Check ordering, duplicates, gaps, restarts, snapshot alignment, attribution, BBO, availability, and costs.
Keep data-quality and funding exclusions separate. **Done:** auditable, reusable replay, identities, sequences, eligibility, timing, and costs.

### Stage 1 — Movement Caps and Wallet Groups

Compute caps and scores independently of policy training. For historical origin $s$, observe executable returns across the full $H$ path:

$$
\begin{aligned} x_s^L(u)&=\log(B_u/A_s),\qquad x_s^S(u)=\log(B_s/A_u),\\
\mathrm{MFE}_s^a&=\max(0,\sup_{s\le u\le s+H}x_s^a(u)),\\
\mathrm{MAE}_s^a&=\max(0,\sup_{s\le u\le s+H}[-x_s^a(u)]),\\
r_{t,a}^{TP}&=Q_{0.90}(\mathrm{MFE}_s^a),\qquad r_{t,a}^{SL}=Q_{0.90}(\mathrm{MAE}_s^a). \end{aligned}
$$

MFE/MAE are maximum favorable/adverse excursions; $Q_{0.90}$ is the historical 90th percentile.
Use lookback-$W$ origins with $s+H\le t$ and outcomes already available at $t$. Calibrate each direction and candidate $H$ separately; retain counts and cap histories.

Caps are raw log distances, not standard deviations or extra volatility multipliers. Separate 90th percentiles imply no 90% joint non-hit guarantee; test maximum-ratio hit rates forward.
Origin sampling/eligibility, update cadence, minimum coverage, and fallback rules remain TBD.

**Wallet scores** adapt *Beyond Anonymous Order Flow*, replacing its ten-second horizon with $H$.
For merged ETH aggressive order $e$: event time $t_e$, sign $s_e=+1$ (buy) or $-1$ (sell), USD notional $n_e$.

$$
\begin{aligned} x_{e,H}&=10^4s_e\frac{m_{t_e+H}-m_{t_e^-}}{m_{t_e^-}},\\
\alpha_{w,H}(T)&=\frac{\sum_{e\in\mathcal E_w(T,H)}n_ex_{e,H}}{\sum_{e\in\mathcal E_w(T,H)}n_e}. \end{aligned}
$$

$m_{t_e^-}$ is the midpoint at the last committed block strictly before the event's block. $m_{t_e+H}$ is the latest committed midpoint by $t_e+H$.
$\mathcal E_w(T,H)$ contains wallet $w$'s qualifying scoring-window orders with outcomes available by $T$.

Require $t_e+H\le T$; reject invalid/missing endpoints and stale prices across gaps. Retain order counts, notional, and coverage; score each candidate $H$ separately.
Positive markout means movement in the order's direction, including the event block; 1 bp = 0.01%.

The score measures directional information, not wallet/strategy profit: no spread, fees, or funding deducted.
Rank eligible wallets into groups; explicitly handle new/insufficient-history wallets rather than assigning zero.
High rank need not imply positive markout or profitable following; an address need not be one person/strategy.

Scoring window, minimum counts/notional, event exclusions, group count/cutoffs, and updates remain TBD.
Event rules include time-sliced orders/liquidations; scores/groups may be frozen or rolling.
Choose on development data, not paper defaults; scoring lookback/cadence may differ from $W$/cap updates.

Use auditable score/group versions and effective intervals; never backfill features with later rankings.
Candidate activity features cover buy/sell notional/counts, distinct wallets, depth/imbalance/share, and order changes.
Scores use aggressive fills; group features may also describe resting orders and quote changes.

For effective wallet group $C_H(t)$ and activity window $\ell$, signed flow is:

$$
F_{C,H}(t,\ell)=\sum_{e:\,w_e\in C_H(t),\,t-\ell\le t_e<t}s_en_e.
$$

Use available events/assignments only; exact features/windows and group-update reattribution remain TBD.
Reattribution means assigning earlier events inside an active window to newly effective groups.
**Done:** traceable caps, scores/groups, aligned anonymous/group sequences, and history/coverage flags.

### Stage 2 — Continuous Policy and Wallet-Feature Comparison

Use a non-recurrent model, e.g. MLP on flattened history; compare inputs with/without wallet features.
Shared inputs are anonymous flow, book, volatility, and costs; match history, eligibility, execution, and budgets.
Output direction probabilities and direction-conditioned ratio distributions; no finite barrier-action grid.

Sample actions; replay exit prices/reasons, fees, PnL, and duration. Maximize $J_0=\mathbb E[R_t]$, where $R_t=10^4g_t/V$ is entry-notional PnL in bps.
$X_t$ is input history; $\pi_\theta(z\mid X_t)$ is the action policy with trainable parameters $\theta$.

Use score-function policy gradients with separately fitted baseline $b_\phi(X_t)$ to reduce variance:

$$
\nabla_\theta J_0=\mathbb E[(R_t-b_\phi(X_t))\nabla_\theta\log\pi_\theta(z\mid X_t)].
$$

Detach the reward-minus-baseline term; do not differentiate through hard first-hit replay.
Pass has zero reward and direction likelihood only, without ratio likelihood. Both penalties are zero.
Distributions/endpoints, optimizer, baseline, regularization, sampling/reuse, and training/checkpoints remain TBD.

Inference selects the highest-probability valid direction and its conditional ratio means; ignore ratios for Pass.
Validate this rule directly: distribution means need not maximize PnL. Baselines are Always Pass, fixed-direction/fixed-ratio, and fixed-horizon, tuned only on development data.

**Done:** reproducible policies and forward wallet-feature comparisons, including uncertainty and failure modes.

### Stage 3 — GRU × Wallet Features

| Architecture | Anonymous inputs | Same inputs + wallet features |
|---|---|---|
| Non-recurrent | A | B |
| GRU | C | D |

Match history, sampling, scoring, eligibility, action rules, costs, execution, splits, and tuning budgets.
Record parameters/compute; reuse Stage 2 only if settings match, otherwise rerun all four. Penalties stay zero.

GRU effects are C−A and D−B; feature effects are B−A and D−C; assess their interaction.
Separate recurrence from longer history; report convergence, seeds, training/validation gaps, exposure, and future PnL.
**Done:** four-cell forward evidence; fix the Stage 4 model using development data only.

### Stage 4 — Holding-Time × Pass Penalties

$$
h_t=(u-t)/H\in[0,1],\qquad U_{\lambda,\eta}=R_t-\lambda h_t-\eta\mathbf1(a=P).
$$

Pass has $R_t=h_t=0$; immediate exits may have $h_t=0$ under the chosen execution convention. $\lambda$ charges bps for holding all of $H$; $\eta$ charges bps per eligible Pass.
Ineligible decisions receive no penalty; holding cost expresses time/exposure preference, not capital opportunity cost.

Maximize $J_{\lambda,\eta}=\mathbb E[U]$ via Stage 2; retrain each pair independently with matched seeds/budgets.
Fix the selected architecture, features, and scoring/update protocol. Search $(\lambda,\eta)\in\Lambda\times E\subset\mathbb R_{\ge0}^2$, including zero on both axes.

Select $\arg\max_{\lambda,\eta}S(\lambda,\eta)$, with $S$ = **unpenalized validation net PnL** at inference.
Refine only on development data under a prespecified protocol; lock the pair/training before forward tests.
Bounds, spacing, refinement/expansion, seed aggregation, budget, and replication across Stage 3 models remain TBD.

**Done:** reproducible PnL surface and forward comparison with $(0,0)$ and both single-penalty axes.
Report seed/window stability, plateaus versus isolated peaks, PnL, participation, and holding-time trade-offs.
This is a magnitude search, not four on/off cases; the best tested pair need not be a global optimum.

## 5. Deliverables and Next Decisions

Deliver auditable market/decision data, excursion distributions/caps, per-$H$ wallet scores, and aligned features.
Include group definitions/effective-update records, policies, sampled-action replay, four-cell/search results, and a forward report.

Before experiments, settle collection duration, splits, $V,\Delta,H,W$, coverage/fallbacks, and feature/sequence definitions.
Also settle scoring/grouping/attribution, normalization, models/distributions, training/update budgets, and penalty-search rules.

Resolve the reference account/fee sources, exit-fee estimate, quote/expiry/duration rules, funding buffer, ticks/ties, and cross-$H$ masks.
These remain development-data choices; freeze selection/update protocols before final testing.

For review, require chronological training/validation and multiple untouched forward tests, with explicit event/receipt/availability times.
Caps, scores, and sequential updates need full $H$ outcomes, even after early trade exits; purge training windows overlapping validation/test.
Scoring/grouping/normalization must use past data under the same causal update rules in all splits; values may evolve under those rules.

Match eligible entries, fees, exclusions, masks, history, execution, and budgets; across $H$, require complete paths for the largest horizon.
Fix cadence, notional, eligibility, inference, and selection budgets before final tests; report exclusion/mask rates separately.

The report's primary metric is unpenalized net PnL, with paired daily/long-block comparisons across seeds, weak periods, stability, and compute.
Include per-trade PnL/bps, losses, participation, direction mix, turnover, trade quality, holding times, ratio concentration, and exit frequencies.
Track overlapping batches/both legs, concurrent trades, net/gross exposure, unrealized PnL, and drawdown; check wallet/activity concentration.

Gains must survive participation/exposure checks; higher activity or penalized reward alone is insufficient. Mostly Pass, no wallet-feature/GRU benefit, and harmful penalties are valid conclusions.

## 6. References

Ding and Zhai, *Beyond Anonymous Order Flow: Wallet Identity as a Feature for Short-Horizon Return Prediction* ([DOI](https://doi.org/10.1145/3858063.3858795)). Supplied PDF in `reference/`: L4 replay, markout scoring, and group features; this plan uses horizon $H$ and development-selected settings.

Fan et al., *Hybrid Actor-Critic Reinforcement Learning in Parameterized Action Space* ([paper](https://ijcai.org/proceedings/2019/316)). Reference for discrete direction plus continuous parameters; H-PPO is not required.

Hyperliquid [L1 schemas](https://hyperliquid.gitbook.io/hyperliquid-docs/for-developers/nodes/l1-data-schemas) and [node repository](https://github.com/hyperliquid-dex/node): replay inputs.
Hyperliquid [Info endpoint](https://hyperliquid.gitbook.io/Hyperliquid-docs/for-developers/api/info-endpoint), [fees](https://hyperliquid.gitbook.io/hyperliquid-docs/trading/fees), and [funding](https://hyperliquid.gitbook.io/hyperliquid-docs/trading/funding): costs and settlement rules.
