# Does It Matter Who Sold? Updating ETH Price Forecasts with Wallet Data

## Motivation

Imagine forecasting the price of ETH perpetual futures on Hyperliquid over the next ten minutes. We track the **midpoint**, the average of the highest bid and lowest ask. We set one price barrier above the midpoint and one below it. Which will the midpoint reach first, or will it reach neither by the deadline?

Five minutes pass. Neither barrier has been reached, and we have seen 100 ETH of selling. Should we revise the odds differently depending on who sold?

In the five minutes before the forecast, wallets A, B, and C bought more ETH than they sold. Wallets D, E, and F sold more than they bought. Identical prices, order books, and anonymous trades could hide two different patterns.

- **Reversal.** A, B, and C sold the 100 ETH, switching from net buyers to net sellers.
- **Continuation.** D, E, and F sold the 100 ETH, remaining net sellers.

A reversal could mean buying pressure has faded. Continued selling could signal persistent selling pressure. Either pattern could also be routine for wallets that often trade both ways.

## Research Question

**When neither barrier has been reached halfway through a forecast, does tracking the original buyers and sellers improve the forecast beyond what anonymous market data alone can tell us?**

We estimate three probabilities at the start and update them once at halfway if the outcome is still unknown. The barriers and deadline stay fixed. The midpoint can reach the upper barrier first, reach the lower barrier first, or reach neither by expiry.

We use two consecutive windows, each half as long as the forecast. We identify net buyers and sellers in the first and follow the same wallets in the second. In the example, these windows cover the five minutes before and the five minutes after the start.

Two models update the same initial forecast on the same unresolved cases. The **baseline** uses anonymous market data from both windows. The **wallet-informed model** also sees how much each original group bought and sold in the second window and what fraction of each group reversed direction. For example, the original buyers could sell a net 100 ETH because one buyer reversed or because a hundred buyers each sold a net 1 ETH. The reversal fraction distinguishes these cases.

We test whether wallet data significantly reduces average multiclass log loss on later, unseen cases. This loss increases as the probability assigned to the actual outcome falls.

## Framework

### Forecast timeline

Let $H$ denote the forecast horizon. For the study, we use horizons of 1, 5, and 30 minutes, starting a forecast every $H$ minutes for each horizon.

Let $t_0$ denote the start, $t_1$ the halfway point ($t_0+H/2$), and $t_2$ the deadline ($t_0+H$). Each observation window includes its start and excludes its end, indicated by a left bracket and a right parenthesis.

| Time | Action |
|---|---|
| First window $[t_0-H/2,t_0)$ | Observe the market and identify net buyers and net sellers. |
| Start $t_0$ | Fix both groups and barriers. Estimate the three probabilities from anonymous first-window data. |
| Second window $[t_0,t_1)$ | Observe the market and track the original groups. |
| Halfway $t_1$ | Have both models update the initial forecast if neither barrier has been reached. |
| After $t_1$ through $t_2$ | For unresolved cases, record the first barrier reached or expiry. |

### Barrier checks and eligibility

Following López de Prado’s (2018) triple-barrier method, we use two price barriers and a deadline. At each sampling time $t$, the midpoint $m(t)$ comes from the last valid quote strictly before $t$. Write the starting midpoint as $m_0=m(t_0)$.

Both barriers lie the same positive log-return distance $r$ from the starting midpoint. Converting back to prices with the natural exponential (base $e$) gives

$$
\text{upper}=m_0e^r,\qquad \text{lower}=m_0e^{-r}.
$$

With $\ln$ denoting the natural logarithm, we pair each horizon with each distance $r\in\{\ln(1.005),\ln(1.01),\ln(1.015)\}$ for nine settings.

Only barrier checks follow a five-second sampling schedule. Let $\tau$ denote this interval. We check from $t_0+\tau$ through $t_2$ inclusive. We classify the outcome $Y$ by the first barrier hit, if any. A hit means the sampled midpoint reaches or crosses a barrier.

| Outcome | Rule |
|---|---|
| Upper first ($U$) | The first hit is at or above the upper barrier. |
| Lower first ($L$) | The first hit is at or below the lower barrier. |
| Expiry ($T$) | Every sample, including the last, lies strictly between the barriers. |

The eligibility indicator $E$ records whether an update is needed. If every sample through $t_1$ lies strictly between the barriers, $E=1$. A hit at or before $t_1$ settles the outcome and sets $E=0$.

### Market and wallet data

We exclude liquidations from both anonymous trades and wallet calculations. We retain all other trades without a minimum size or count.

Use window index $j=0$ for the first window and $j=1$ for the second. In each window, the anonymous market history $\mathcal M_j$ contains prices, order books, and trades. The feature extraction function $\phi_j$ converts this history into a market feature vector $X_j=\phi_j(\mathcal M_j)$. Neither vector includes wallet identities or summaries.

Ding and Zhai (2026) study wallet identity in short-horizon return prediction. We treat each address as a separate wallet and form two groups anew for each forecast. We count each trade’s ETH volume only for the **aggressor**, the wallet whose order immediately executes against an existing order.

For wallet $i$ in window $j$, denote aggressive buying and selling volumes in ETH by $B_i^{(j)}$ and $S_i^{(j)}$, respectively. At $t_0$, **original net buyers** have $B_i^{(0)}>S_i^{(0)}$ and **original net sellers** have $B_i^{(0)}<S_i^{(0)}$. We exclude ties and keep membership fixed even if wallets switch sides or stop trading.

For either original group $G$, we calculate second-window total buying $B_G$, total selling $S_G$, and net buying $V_G$ in ETH.

$$
B_G=\sum_{i\in G}B_i^{(1)},\qquad S_G=\sum_{i\in G}S_i^{(1)},\qquad V_G=B_G-S_G.
$$

We also calculate the fraction of all original group members in each category using only second-window aggressive trades.

| Behavior | Original net buyer | Original net seller |
|---|---|---|
| Continued | Bought more than sold | Sold more than bought |
| Reversed | Sold more than bought | Bought more than sold |
| Balanced | Bought and sold equal positive amounts | Same |
| Inactive | Made no aggressive trades | Same |

For an empty group, all four fractions are zero. The wallet feature vector $W$ combines three volumes and four fractions per group for 14 inputs.

## Targets

All three forecasts predict the same outcome. Let $y$ denote any of $U$, $L$, or $T$. Write probability as $P$ and read the vertical bar $\mid$ as “given.” Denote the initial, baseline, and wallet-informed probabilities of outcome $y$ by $p_0(y)$, $p_B(y)$, and $p_W(y)$, respectively.

$$
\begin{aligned}
p_0(y)&=P(Y=y\mid X_0) &&\text{initial},\\
p_B(y)&=P(Y=y\mid X_0,X_1,E=1) &&\text{baseline update},\\
p_W(y)&=P(Y=y\mid X_0,X_1,W,E=1) &&\text{wallet-informed update}.
\end{aligned}
$$

Both updates use the same market features and the knowledge that neither barrier has been reached. Only the wallet-informed update uses $W$.

## Model

We fit three models separately for each of the nine settings. A hat marks an estimate, so $\hat p(y)$ is the estimated probability of outcome $y$. Bold $\mathbf p$ collects the probabilities in the order $U,L,T$.

### Initial forecast

The initial model $f_0$ gives each outcome a score. The softmax function converts each score to a probability by dividing its exponential by the sum of all three exponentials.

$$
\hat{\mathbf p}_0=\operatorname{softmax}(f_0(X_0)).
$$

### Halfway updates

Bayes’ rule explains how new evidence changes the odds of one outcome relative to another. The evidence includes eligibility and new features $Z$. The baseline uses $Z=X_1$ and the wallet-informed model uses $Z=(X_1,W)$.

Let $k$ denote another outcome. Write $\ell_y$ and $\ell_k$ for the likelihoods of the new evidence given $X_0$ and the respective outcomes. The updated log odds equal the initial log odds plus the log likelihood ratio.

$$
\ln\frac{P(Y=y\mid X_0,Z,E=1)}{P(Y=k\mid X_0,Z,E=1)}
=\ln\frac{p_0(y)}{p_0(k)}+\ln\frac{\ell_y}{\ell_k}.
$$

We model this change by learning one adjustment per outcome. The baseline function $g_B$ and the wallet-informed function $g_W$ each add their three adjustments to the same initial log probabilities. We take the logarithm component by component.

$$
\begin{aligned}
\hat{\mathbf p}_B&=\operatorname{softmax}\bigl(\ln\hat{\mathbf p}_0+g_B(X_0,X_1)\bigr),\\
\hat{\mathbf p}_W&=\operatorname{softmax}\bigl(\ln\hat{\mathbf p}_0+g_W(X_0,X_1,W)\bigr).
\end{aligned}
$$

The difference between the adjustments for $y$ and $k$ gives the change in their log odds. Equal adjustments leave all probabilities unchanged.

### Training

Each model minimizes mean multiclass log loss. The loss per observation is the negative natural logarithm of the probability assigned to the observed outcome, $-\ln\hat p(Y)$, measured in nats.

The initial model uses all training cases. Both updates train on the same eligible subset. For each such case, both receive the same out-of-sample initial forecast, fitted only on earlier observations whose outcomes were known at $t_0$.

## Evaluation

We split the data once, chronologically, into training, validation, and test periods. We develop the models on the first two and evaluate them on the last.

Here $i$ indexes test cases. For each case, $Y_i$ is the observed outcome, $E_i$ indicates eligibility, and $\hat p_{B,i}$ and $\hat p_{W,i}$ are the baseline and wallet-informed probability distributions.

For each eligible case, the improvement $d_i$ is the baseline loss minus the wallet-informed loss. Index the eligible cases from 1 to their total count $N$. Denote their mean improvement by $\widehat\Delta$.

$$
d_i=\ln\frac{\hat p_{W,i}(Y_i)}{\hat p_{B,i}(Y_i)},\qquad
\widehat\Delta=\frac{1}{N}\sum_{i=1}^N d_i.
$$

For example, suppose the upper barrier is reached first. If the baseline assigned it probability 0.20 and the wallet-informed model assigned it 0.30, the improvement is $\ln(0.30/0.20)\approx 0.405$ nats.

Write expectation as $\mathbb E$ and the expected improvement among eligible cases as $\Delta=\mathbb E[d_i\mid E_i=1]$. We test the null hypothesis of no positive improvement ($H_0:\Delta\leq 0$) against the alternative of a positive improvement ($H_1:\Delta>0$). A statistically significant reduction in mean loss supports adding the 14 wallet features to anonymous market data at halfway.

## References

Ding and Zhai (2026). *Beyond Anonymous Order Flow: Wallet Identity as a Feature for Short-Horizon Return Prediction*. [arXiv:2611.05218](https://arxiv.org/abs/2611.05218).

López de Prado, M. (2018). *Advances in Financial Machine Learning*. Wiley, Chapter 3, “Labeling”.
