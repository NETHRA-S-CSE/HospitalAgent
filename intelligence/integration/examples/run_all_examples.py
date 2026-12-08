"""Execute all Member 2 STEP 14 integration examples and persist sample JSON outputs."""

from __future__ import annotations

import json

from intelligence.integration.examples.common_fixtures import SAMPLE_OUTPUT_DIR
from intelligence.integration.examples.forecasting_examples import run_forecasting_examples
from intelligence.integration.examples.optimization_examples import run_optimization_examples
from intelligence.integration.examples.simulation_examples import run_simulation_examples


def main() -> None:
    SAMPLE_OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    fc = run_forecasting_examples()
    opt = run_optimization_examples()
    sim = run_simulation_examples()

    (SAMPLE_OUTPUT_DIR / "forecasting_samples.json").write_text(json.dumps(fc, indent=2), encoding="utf-8")
    (SAMPLE_OUTPUT_DIR / "optimization_samples.json").write_text(json.dumps(opt, indent=2), encoding="utf-8")
    (SAMPLE_OUTPUT_DIR / "simulation_samples.json").write_text(json.dumps(sim, indent=2), encoding="utf-8")

    summary = {
        "forecasting_keys": list(fc.keys()),
        "optimization_keys": list(opt.keys()),
        "simulation_keys": list(sim.keys()),
        "sample_output_dir": str(SAMPLE_OUTPUT_DIR),
    }
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
