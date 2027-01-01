### Routing and charging an electric green-taxi fleet with limited public fast chargers

Reframed from "Electric vehicle routing with charging and time windows" (customer deliveries) to fit the taxi and charging data. The full study is in [report.pdf](../report/report.pdf).

- **Decision maker:** The operator of an electric green-taxi fleet in New York City that leases cars to drivers by the shift.
- **Decision:** Which trips each taxi serves and in what order, and when, where and how much it charges.
- **Model:** Electric vehicle-routing problem with time windows, optional trips, battery state-of-charge, partial charging and charger capacity. Each taxi must return with at least as much charge as it started with.
- **Master's-level angle:** Taxis compete for a few fast chargers; plans are also tested under uncertain travel times and energy use.
- **Methods and data:** Mixed-integer programming (MIP) for small cases; our own adaptive large-neighborhood search for full shifts; a network-flow upper bound to judge its quality. Data are TLC green-taxi trips, TLC taxi zones and NYC municipal charging sessions.
- **Evaluation:** Compare with current practice, end-of-shift charging and a gasoline fleet on profit, trips served, empty miles, charger queues and emissions.
