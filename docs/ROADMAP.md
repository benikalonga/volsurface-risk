# Roadmap

## Known limits

- Flat rates and dividend yield. No discrete dividends.
- SVI slices are fitted one by one. Calendar arbitrage is reported, not prevented.
- Scenarios use a parallel volatility shock and are simulated, not historical.
- Everything runs in one process on the CPU.

## Planned sessions

1. **Joint surface fit.** Fit all maturities together (SSVI or constrained SVI). Done when 500 noisy surfaces show no butterfly or calendar violation and the median error stays under 30 bp.
2. **Local stochastic volatility.** Extract Dupire local volatility and calibrate the leverage function with a particle method. Done when the model reprices the vanilla surface within 10 bp.
3. **Exotics.** Barriers, autocallables and Bermudans, with control variates and Longstaff-Schwartz. Done when each product agrees with a PDE or closed form within three standard errors.
4. **Adjoint Greeks.** Reverse-mode differentiation through the simulation. Done when all Greeks cost under five times one price and match bump-and-revalue.
5. **Risk at scale.** Batch revaluation of 10,000 positions over 1,000 scenarios in under 10 seconds, with VaR backtesting (Kupiec and Christoffersen).
