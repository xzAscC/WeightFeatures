# WeightFeatures

- Require step-0 calibration, the applicable layer-0 identity and a planted-direction
  recovery curve before making claims about a model family. Report detection limits.
- Each axis defines its own population, stratum, zero-sum contrast, read position and
  scorer. Adding or removing an axis must leave every other axis byte-identical.
- Say “unresolved by this panel” for unselected features. Report raw, contextual
  and calibrated measures together.
- Pin checkpoint revisions, verify stage parents against step zero, and check
  adapter output identities. Use FP32 for projections, differences and edits.
- Stream projections, top lists and moments. Never persist raw z tensors.
- Separate discovery, replication, calibration and evaluation by document and
  template. Remove 13-token overlaps with benchmarks and stage training data.
  Store no harmful completions. Only score fixed generic refusal alternatives.
- Commit no private data, identifiers, credentials, local paths or model files.
  Space HTTP requests by at least 3.5 seconds. Stop on rate limits.
- Shard runs into resumable atomic units under one hour. Fail on nonfinite
  values. Include configuration and input fingerprints with every result.
- Run `uv run pytest -q` on CPU. Open a draft PR for independent review and
  never merge your own PR. Never launch cluster work without authorization.
