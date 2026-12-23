# Wallet-Group Information for Predicting Barrier-Stopped Midpoint Outcomes

## Motivation

Suppose we set two price barriers for ETH on Hyperliquid, one above and one below the current price. We estimate the probability of each of three outcomes over the next ten minutes. The price reaches the upper barrier first, reaches the lower barrier first, or reaches neither by the deadline.

Five minutes later, neither barrier has been reached. We have seen 100 ETH of selling since the forecast. Should we update the probabilities differently depending on who sold?

Suppose wallets A, B, and C were net buyers in the five minutes before the forecast, while D, E, and F were net sellers. Consider two ways the same 100 ETH of selling could arise.

- **Reversal.** A, B, and C sold the 100 ETH and became net sellers.
- **Continuation.** D, E, and F sold the 100 ETH and remained net sellers.

Prices, order books, and anonymous trade histories can be identical in both cases. Wallet IDs reveal the difference. A reversal may signal fading buying pressure, while continued selling may signal persistent selling pressure. Either pattern could also reflect routine two-way trading.

## Research Question

**When neither price barrier has been reached halfway to the deadline, does linking each wallet’s recent trades to its earlier buying or selling improve the updated probabilities of the three outcomes?**

### Initial forecast

At time $t_0$, we use the midpoint $m_0$ of the best bid and best ask as the reference price. We fix the upper and lower barriers at $m_0 e^r$ and $m_0 e^{-r}$, corresponding to log returns of $+r$ and $-r$. The deadline is $t_0+H$.

We estimate the three probabilities using prices, order books, and anonymous trades from $[t_0-H/2,t_0)$. We also record two lists of wallet IDs.

For each trade, we count ETH volume only for the **aggressor**, the wallet whose order executes against an existing order. **Net buyers** bought more than they sold, and **net sellers** sold more than they bought. We exclude ties and freeze both lists at $t_0$.

### Halfway update

At $t_1=t_0+H/2$, we update the forecast once if the midpoint has touched neither price barrier up to and including $t_1$. The original barriers and deadline stay fixed.

For each eligible case, we compare two forecasts.

- **Baseline.** Uses the initial market data and probabilities, plus prices, order books, and anonymous trades from the equally long interval $[t_0,t_1)$.
- **Wallet-informed.** Adds group summaries based on the same aggressor rule. For each original group, we measure total buying, total selling, net ETH volume, and the fractions of members who reversed direction, continued in the same direction, traded equal amounts on both sides, or made no trades.

These fractions distinguish a reversal by one large wallet from a reversal by many small wallets, even when the group’s net volume is the same.

We compare average **multiclass log loss** on the same eligible cases from later, unseen periods. The less probability a forecast assigns to the observed outcome, the greater the loss. A lower average loss for the wallet-informed forecast indicates that linking trades across the two intervals improves the update.

## Framework

## Targets

## Model

## References
