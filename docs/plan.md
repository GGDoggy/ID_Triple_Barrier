# L4-Based Trading Decisions on Hyperliquid Mainnet ETH

Research plan v2.1 · Updated: 2026-12-10 · [v2 snapshot](plans/plan-v2.md) · [v1 record](.wiki/wiki/topics/l4-trading-plan-v1.md)

## 1. Goal and Research Direction

Use address-attributed Level-4 (L4) data to learn when to trade Hyperliquid mainnet ETH, in which direction, and at what profit-taking and stop-loss distances. At fixed decision intervals, the model chooses **Long, Short, or Pass** and two **continuous ratios in $[0,1]$**. The primary objective is **net trading PnL after fees**.

The research reconstructs the market, derives historical price-movement scales, scores wallets by historical signed midpoint markout, and learns trading decisions using score-group activity. Beyond Anonymous Order Flow informs wallet scoring and identity features; the scoring horizon is the plan's maximum holding time $H$, and scoring/grouping parameters remain TBD. GRU is a comparison model, not a required architecture.

The plan answers five questions:

1. Can joint direction and barrier decisions generate positive future net PnL?
2. Do adaptive barriers improve on fixed-ratio and fixed-horizon strategies?
3. Do wallet-score group features add value beyond anonymous aggregate flow?
4. Does GRU improve training or future performance, and does its effect depend on wallet-score group features?
5. Which holding-time and Pass penalties maximize validation net PnL, and do their benefits persist forward?

The work proceeds through five stages: **data foundation → movement scales and wallet scoring → continuous trading decisions → GRU × wallet-score feature comparison → penalty-grid optimization**. All experiments remain planned.

## 2. Shared Trading Environment

- Decide every fixed interval $\Delta$. An eligible decision opens one fixed-notional $V$ Long or Short batch, or chooses Pass. Entries may overlap; Long and Short batches may coexist. Pass leaves existing trades unchanged.
- Each trade has maximum holding time $H$. Its movement scales and barrier distances are fixed at entry. Exit at the first profit-taking barrier, stop-loss barrier, or expiry at $H$, closing the original ETH quantity in full.
- Long enters at best ask and exits at best bid; Short enters at best bid and exits at best ask. Both legs pay applicable taker fees. Use the actionable exit quote, including overshoot; a barrier is a trigger, not a guaranteed fill price.
- Exclude entries whose full maximum holding interval could cross a funding settlement. Require $t+H+b<T_f$, where $T_f$ is the next settlement and $b$ is an execution buffer (TBD). Funding cash flows are omitted. Exclusions are environment restrictions, not learned Pass actions.
- This is a BBO-based research execution model. Depth-dependent fills, additional slippage, own impact, capital, margin, and liquidation are outside scope. Quote availability, latency, and expiry execution conventions are TBD; the funding exclusion must cover actual execution timing.

Let $A_t,B_t$ be the eligible entry ask and bid, $u$ the action-specific exit time, and $f_t,f_u$ actual taker fee rates. Quantities are $q^L=V/A_t$ and $q^S=V/B_t$. Net outcomes are:

$$
\begin{aligned}
g_t^L&=q^L(B_u-A_t)-f_tV-f_uq^LB_u,\\
g_t^S&=q^S(B_t-A_u)-f_tV-f_uq^SA_u,\qquad g_t^P=0.
\end{aligned}
$$

The spread is already reflected in execution prices. Exit notional varies with price and is not reset to $V$. Use a **common reference account's historical effective fee path** across models; future fees enter features only when already known. The decision-time exit-fee estimate $\widehat f_{\mathrm{out},t}$ is TBD; realized PnL uses actual fees.

For direction $a$, Stage 1 supplies log-distance caps $r_{t,a}^{TP},r_{t,a}^{SL}$. Fee-break-even favorable minima and zero adverse minima give:

$$
\begin{aligned}
d_{\min,t,L}^{TP}&=\log\frac{1+f_t}{1-\widehat f_{\mathrm{out},t}},\qquad
d_{\min,t,S}^{TP}=\log\frac{1+\widehat f_{\mathrm{out},t}}{1-f_t},\\
d_{t,a}^{TP}&=d_{\min,t,a}^{TP}+k_t^{TP}(r_{t,a}^{TP}-d_{\min,t,a}^{TP}),\qquad
d_{t,a}^{SL}=k_t^{SL}r_{t,a}^{SL},\quad k_t^{TP},k_t^{SL}\in[0,1].
\end{aligned}
$$

| Direction | Profit-taking trigger | Stop-loss trigger |
|---|---|---|
| Long | $B_u\ge A_t\exp(d_{t,L}^{TP})$ | $B_u\le A_t\exp(-d_{t,L}^{SL})$ |
| Short | $A_u\le B_t\exp(-d_{t,S}^{TP})$ | $A_u\ge B_t\exp(d_{t,S}^{SL})$ |

Mask a direction when its favorable cap is below its fee-break-even minimum; equality gives a zero-width favorable range. A zero adverse ratio may trigger immediate liquidation because of the spread: retain its actual fees and duration, rather than treating it as Pass. Fee-estimate error means the favorable minimum is only an estimated break-even level. Tick rounding and event/expiry tie conventions are TBD.

## 3. Shared Evaluation Design

Use chronological development and multiple forward test periods: fit historical transforms and policies using past data, select settings on validation data, then evaluate on untouched future data.

- Features use only information available at decision time. Preserve event and receipt/availability times and define when a quote becomes actionable.
- Movement-scale calibration and wallet scoring use only complete, matured $H$-length outcomes already available at the update time. Scoring, score-group definitions, and normalization use past data; update schedules are TBD. Never retrospectively rewrite earlier scores, group assignments, or features using later information. If scores/groups roll forward, replay the same causal update protocol during training, validation, and testing.
- Purge training origins whose full $H$ outcome windows overlap validation or test. Keep complete paths even when a sampled trade exits early. Under sequential batch updates, wait for outcome maturity; parameter-update cadence is TBD.
- Compare on common eligible decisions with identical fees, funding exclusions, action masks, history, and execution rules. Any comparison across $H$ uses a common entry range with complete paths for the largest candidate $H$.
- Fix decision cadence, notional, eligibility, inference, and model-selection budgets before final testing. Missing or funding-excluded data are excluded decisions, not Pass actions. Report direction-mask and exclusion frequencies separately.

**Primary measure:** total unpenalized net trading PnL. Also report PnL per trade and entry-notional bps, loss frequency, participation, Long/Short mix, turnover, holding-time distribution, barrier-ratio distributions, and profit-taking/stop-loss/expiry/immediate-exit frequencies.

Account for overlapping batches separately, including both execution legs. Track concurrent batches, net/gross exposure, unrealized PnL, and drawdown. These describe trading PnL, not returns on portfolio capital. Assess paired differences across days or sufficiently long blocks; use multiple training seeds and report uncertainty, weak periods, training cost, and stability. Check whether gains merely reflect participation or exposure.

## 4. Research Stages

### Stage 0 — Build Market Replay and Model Inputs

**Purpose:** produce replayable, address-attributed history for movement scales, wallet scoring and score-group features, policy inputs, and outcome calculation.

Collect L4 snapshots, order additions/updates/removals and statuses, maker/taker-attributed fills, block/event/receipt times, BBO, effective fee states, and funding settlement schedules. Reconstruct order lifecycles and merge fills belonging to the same aggressive order where needed.

| Layer | Output |
|---|---|
| Market | Reconstructed events, BBO, selected depth, and replay-quality flags. |
| Flow and identity | Buy/sell flow, counts, additions/cancellations, and retained wallet/order IDs. |
| Book dynamics | Bid/ask changes, spread, best depth, and a small set of depth/price/imbalance sequences; exact features TBD. |
| Volatility and costs | Historical changes on both bid and ask sides, fee inputs, and time to settlement; exact volatility features TBD. |

Validate snapshot alignment, ordering, duplicates, gaps, restarts, attribution, BBO reconstruction, feature availability, and cost coverage. Retain fixed-length input sequences; sampling frequency and lookback are TBD. Keep data-quality exclusions separate from funding restrictions.

**Done when:** replay, identities, input sequences, eligibility, timing, and costs are auditable and reusable.

### Stage 1 — Build Historical Movement Scales and Wallet-Score Groups

**Purpose:** produce causal barrier caps, historical wallet scores, and score-group activity sequences, independently of policy training.

For historical origin $s$, define executable favorable log returns and full-$H$ excursions:

$$
\begin{aligned}
x_s^L(u)&=\log(B_u/A_s),\qquad x_s^S(u)=\log(B_s/A_u),\\
\operatorname{MFE}_s^a&=\max(0,\sup_{s\le u\le s+H}x_s^a(u)),\qquad
\operatorname{MAE}_s^a=\max(0,\sup_{s\le u\le s+H}[-x_s^a(u)]),\\
r_{t,a}^{TP}&=Q_{0.90}(\operatorname{MFE}_s^a),\qquad
r_{t,a}^{SL}=Q_{0.90}(\operatorname{MAE}_s^a),\quad s\in\mathcal S_t.
\end{aligned}
$$

$\mathcal S_t$ contains complete historical origins in lookback window $W$ with $s+H\le t$ and outcomes already available at $t$; sampling and quality/eligibility conventions are TBD. These raw log-excursion quantiles are the maximum movement scales, not standard deviations or an extra volatility multiplier. Calibrate each direction and each candidate $H$ separately; $W$, update cadence, minimum coverage, and insufficient-history handling are TBD.

Always observe the full path even when a candidate policy would exit early. Record sample counts and cap histories. Separate 90th percentiles do not imply 90% joint non-hit probability; measure actual maximum-ratio hit rates forward.

Score ETH wallets using the notional-weighted signed midpoint markout method in Beyond Anonymous Order Flow, replacing its ten-second horizon with **the plan's maximum holding time $H$**. Calculate scores and groups separately for each candidate $H$. Scoring always observes the full $H$ horizon, even if a candidate policy would exit early through a barrier.

Merge fills belonging to the same aggressive order, retaining wallet, market, order identity, direction, and total executed USD notional. For aggressive order $e$, let $t_e$ be its event time, $s_e=+1$ for a buy and $s_e=-1$ for a sell, and $n_e$ its executed USD notional. Let $m_{t_e^-}$ be the midpoint at the close of the last committed block strictly before the event's block, and $m_{t_e+H}$ the latest midpoint committed by $t_e+H$. Define:

$$
x_{e,H}=10^4s_e\frac{m_{t_e+H}-m_{t_e^-}}{m_{t_e^-}}.
$$

The markout is in bps; a positive value means price moved in the aggressor's direction. It includes the event block's price change and does not deduct spread, fees, or funding. It measures directional price information, not actual wallet-account profit or the strategy's executable net PnL. Strategy rewards and evaluation continue to use Section 2's net trading outcomes.

At score update time $T$, let $\mathcal E_w(T,H)$ contain wallet $w$'s qualifying ETH aggressive orders in the historical scoring window. Require $t_e+H\le T$ and actual availability of the completed outcome by $T$. Exclude orders with invalid or missing endpoint prices; stale states carried across data gaps must not create artificial markouts. Define:

$$
\alpha_{w,H}(T)=
\frac{\sum_{e\in\mathcal E_w(T,H)}n_ex_{e,H}}
{\sum_{e\in\mathcal E_w(T,H)}n_e}.
$$

Retain qualifying order counts, total executed notional, and coverage alongside each score. Rank eligible wallets by $\alpha_{w,H}(T)$ and form score groups. Group count and cutoffs are TBD; do not assume deciles or a top-decile cohort. Define explicit handling for new and insufficient-history wallets rather than treating them as zero-score observations. A high relative rank does not guarantee a positive markout or profitable following trades.

**Scoring-window length, minimum order-count/notional requirements, event eligibility and exclusions (including TWAP and liquidations), group count/cutoffs, update cadence, and frozen versus rolling scores/groups are all TBD.** Do not import the reference paper's numerical settings as requirements. Select the protocol on development data and lock it before final testing. The scoring window is distinct from movement-scale lookback $W$ and need not share its length or update cadence.

Serve updated scores and group assignments only from their availability/effective time onward; never backfill earlier features with a later ranking. Keep the score version, assignment, and effective interval auditable. If using rolling updates, apply the same prespecified causal procedure in training, validation, and testing. An address is not necessarily a person or one strategy; score groups are historical behavioral summaries, not ground-truth trader types.

Construct current activity features by attributing trades, orders, and quotes to the wallet's effective score group. Candidate features include signed aggressive notional, buy/sell notional and counts, distinct buyer/seller breadth, quoted depth and imbalance, market-depth share, and additions/cancellations/modifications or quote-depth changes. For group $C_H(t)$ and aggregation window $\ell$, signed flow is:

$$
F_{C,H}(t,\ell)=
\sum_{\substack{e:\,w_e\in C_H(t)\\t-\ell\le t_e<t}}s_en_e.
$$

Use only events and group assignments available at decision time. At a group update, define whether an aggregation window reattributes already observed events to the newly effective group or retains each event's historical assignment; this convention is TBD and must be consistent and auditable. Scores are estimated from aggressive executions, but group activity features may also describe those wallets' current resting orders and quote changes. Exact features, aggregation windows, sequence frequency, and normalization remain TBD.

**Done when:** every usable decision has traceable movement caps, effective wallet scores and group assignments, aligned anonymous/score-group sequences, and explicit history/coverage flags.

### Stage 2 — Learn Direction and Continuous Barrier Ratios; Compare Wallet-Score Features

**Purpose:** learn profitable continuous actions without GRU and measure wallet-score group features' incremental contribution.

Use a non-recurrent sequence baseline, such as an MLP on flattened history; architecture details are TBD. Compare **anonymous flow + book + volatility/cost inputs** against the same inputs **plus wallet-score group activity sequences**. Keep history, eligibility, execution, and model-selection budgets comparable.

The policy outputs direction probabilities and direction-conditioned continuous ratio distributions. Training samples $z_t=(a_t,k_t^{TP},k_t^{SL})$; inference emits one direction and two continuous numbers in $[0,1]$. **Do not discretize ratios or enumerate a finite barrier-action grid.** Distribution family, endpoint handling, and exact heads are TBD; Beta distributions are a candidate, not a fixed choice.

Replay sampled actions to obtain their exact exit prices, reasons, fees, net PnL, and durations. Under the external-market and independent-batch assumptions, replay can evaluate any proposed continuous action, but need not enumerate the continuum. Define $R_t(z)=10^4g_t(z)/V$ and maximize:

$$
J_0(\theta)=\mathbb E_{t,z\sim\pi_\theta}[R_t(z)],\qquad
\nabla_\theta J_0=\mathbb E[(R_t(z)-b_\phi(X_t))\nabla_\theta\log\pi_\theta(z\mid X_t)].
$$

Use score-function policy gradients with a state-dependent baseline to reduce variance; do not backpropagate through hard first-hit replay. Detach the reward/baseline advantage in the policy update and train the baseline separately. Pass contributes only its direction likelihood, with zero reward and no ratio likelihood. Optimizer, baseline, sampling/reuse budgets, regularization, and checkpoint rules are TBD. No holding-time or Pass penalty is used here.

At inference, choose the highest-probability valid direction and its two conditional distribution means; ignore ratios for Pass. Validate this deterministic rule directly, since a distribution mean need not maximize PnL. Deployment rounding and endpoint conventions are TBD.

Compare with **Always Pass**, fixed-direction/fixed-ratio strategies, and fixed-horizon strategies. Baseline ratios and horizons are selected only on development data. Report net PnL, participation, holding times, ratio concentration, immediate exits, exposure, activity concentration, and training stability across seeds. Check whether feature-set gains merely reflect participation, exposure, or concentration in a few active wallets.

**Done when:** a reproducible continuous-action policy and future-period wallet-score feature comparison exist, including uncertainty and failure modes.

### Stage 3 — Compare GRU and Wallet-Score Features in a 2x2 Design

**Purpose:** distinguish wallet-score group features, recurrent modeling, and their interaction under the same pure-PnL objective.

| Model | No wallet-score group features | With wallet-score group features |
|---|---|---|
| Non-recurrent baseline | Flattened anonymous sequences | Same sequences plus score-group activity |
| GRU | Anonymous sequences in time order | Same sequences plus score-group activity |

Use the same wallet-scoring protocol across all four cells, with equal history lengths, sampling, feature availability, continuous action rules, costs, and splits. Keep tuning budgets comparable and record parameter counts and computation. Reuse Stage 2 runs only if settings remain identical; otherwise rerun all four cells. GRU dimensions and other architecture settings are TBD.

Measure GRU's effect within each wallet-score feature condition and the feature increment within each architecture. Examine interaction, convergence, seed variability, training/validation gaps, compute cost, future PnL, and exposure. Do not attribute a longer input history to recurrence. Keep both penalties zero.

**Done when:** four-cell forward evidence quantifies both effects and their interaction. Select and fix the primary Stage 4 model using development data only.

### Stage 4 — Optimize Holding-Time and Pass Penalties on a Two-Dimensional Grid

**Purpose:** find validation net-PnL maxima over penalty magnitudes, then test the selected settings forward.

For a trade with actual exit $u$, define $h_t(z)=(u-t)/H\in[0,1]$ under the chosen maximum-duration execution convention; immediate exits may have zero duration. For Pass, $R_t=h_t=0$. Train each parameter pair on:

$$
U_{\lambda,\eta}(z,t)=R_t(z)-\lambda h_t(z)-\eta\mathbf1(a=P),\qquad
J_{\lambda,\eta}(\theta)=\mathbb E[U_{\lambda,\eta}].
$$

$\lambda$ is the bps cost of holding for all of $H$; $\eta$ is the bps cost of Pass at one eligible decision. Replace reward with this utility in Stage 2's policy-gradient training. Funding-restricted or invalid decisions receive no Pass penalty. Holding cost is an explicit exposure/time preference, not a capital-opportunity cost derived from this unconstrained environment.

Search $(\lambda,\eta)\in\Lambda\times E\subset\mathbb R_{\ge0}^2$, including zero on both axes. **This is a two-dimensional magnitude grid, not a four-cell on/off experiment.** Bounds, spacing, coarse-to-fine refinement, boundary expansion, seed aggregation, and search budget are TBD. Retrain each pair independently with the same seed set and comparable budgets; keep the Stage 3-selected architecture, features, and wallet-scoring/group-update protocol fixed.

Score the deployed inference rule by **unpenalized validation net PnL** $S(\lambda,\eta)$ and select $(\lambda^*,\eta^*)\in\arg\max S$. Refine promising regions only on development data under a prespecified protocol. Lock the chosen pair and final training procedure before untouched forward tests. A finite grid yields the best tested setting, not proof of a continuous global optimum.

Report the PnL surface, seed/window stability, and broad plateaus versus isolated peaks. Compare with $(0,0)$ and both single-penalty axes; examine participation, trade quality, durations, boundary-ratio concentration, immediate exits, turnover, drawdown, and exposure. Increased activity or penalized reward alone is not improvement. Whether to repeat selected pairs across all four Stage 3 models is TBD.

**Done when:** the search is reproducible and forward results quantify the selected penalties' gains or losses in actual PnL and their time/participation trade-offs.

## 5. Deliverables and Next Decisions

The final package contains auditable market/decision datasets, historical excursion distributions and caps, per-$H$ wallet scoring datasets and scores, group definitions and effective/update records, aligned anonymous/score-group sequences, continuous policies, replayed sampled-action outcomes, the GRU/wallet-score feature comparison, penalty-grid records, and a forward-performance report.

Version 2.1 replaces v2's ClusterLOB-inspired behavioral clustering with wallet markout scoring at horizon $H$ and score-group activity features. Scoring and grouping parameters remain TBD rather than restoring v1's fixed numerical cohort protocol. The continuous barriers, execution environment, pure-PnL comparison, and penalty-grid design are retained. The complete [v2 snapshot](plans/plan-v2.md) is preserved; v1 remains in the wiki.

The following choices are **TBD** until settled on development data before their experiments:

- $V$, $\Delta$, $H$ and any candidate horizons, $W$, origin sampling, quantile update cadence, minimum coverage, and fallback rules.
- Exact anonymous/score-group flow, book, and volatility features; depth levels, aggregation windows, sequence frequency/lookback, and normalization.
- Wallet scoring-window length, minimum order-count/notional requirements, event eligibility/exclusions, group count/cutoffs, update cadence, frozen versus rolling protocol, insufficient-history handling, and aggregation-window attribution at group updates.
- Non-recurrent/GRU architectures, continuous distribution family and endpoint behavior, optimizer/baseline, sampling and reuse, regularization, training/checkpoint budgets, and parameter-update cadence.
- Collection duration and train/validation/test windows; reference account, historical fee sources, and decision-time exit-fee estimation.
- Quote availability, execution/expiry timing, duration convention, tick rounding, tie handling, funding-boundary buffer, and direction-mask comparability across horizons.
- $\lambda,\eta$ grid bounds/spacing/refinement, seed aggregation, selection rules, and optional replication across Stage 3 models.

Fees remain on an external common path. If strategy volume is allowed to alter fee tiers, revisit policy state and replay outcomes. Mostly choosing Pass, no wallet-score feature or GRU benefit, and penalties reducing PnL are valid conclusions.

## 6. References

- Ding and Zhai, *Beyond Anonymous Order Flow: Wallet Identity as a Feature for Short-Horizon Return Prediction*. [DOI](https://doi.org/10.1145/3858063.3858795). Supplied PDF: L4 reconstruction, signed midpoint markout, notional-weighted wallet scoring, and score-group activity features. Version 2.1 uses horizon $H$; other scoring/grouping parameters are selected on development data rather than copied from the paper.
- Fan et al., *Hybrid Actor-Critic Reinforcement Learning in Parameterized Action Space*. [Paper](https://ijcai.org/proceedings/2019/316). Methodological reference for discrete direction plus continuous parameters; H-PPO is not a required optimizer.
- [Hyperliquid L1 data schemas](https://hyperliquid.gitbook.io/hyperliquid-docs/for-developers/nodes/l1-data-schemas) and [official node repository](https://github.com/hyperliquid-dex/node): replay inputs.
- [Hyperliquid Info endpoint](https://hyperliquid.gitbook.io/Hyperliquid-docs/for-developers/api/info-endpoint), [fees](https://hyperliquid.gitbook.io/hyperliquid-docs/trading/fees), and [funding](https://hyperliquid.gitbook.io/hyperliquid-docs/trading/funding): fee states and settlement-exclusion rules.
