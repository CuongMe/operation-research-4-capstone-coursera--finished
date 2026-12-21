### 1. Electric vehicle routing with charging and time windows
- **Decision:** Assign customer visits and charging stops to a fleet of electric vehicles.
- **Model:** Capacitated vehicle-routing problem with time windows, battery state-of-charge, charger capacity, and possibly delivery priorities.
- **Master's-level angle:** Account for uncertain travel times or energy use; optimize cost and service jointly.
- **Methods and data:** Mixed-integer programming (MIP) for small cases; adaptive large-neighborhood search or tabu search for larger ones. Use public road distances, delivery locations, vehicle specifications, and charger locations; calibrate energy use by distance or elevation if available.
- **Evaluation:** Compare with conventional vehicle routing and measure distance, lateness, charging time, and emissions.
