# Nano routing profile

`routing_inputs.json` is the original `inputs.json`, in request order. It includes the text of the five
source files at `f705fd71dd2804ac2ab418945b1aab5567c1dd49`, the producer revision. The server at that
revision uses its own 27-token placement profile. A different placement can change greedy decoding.

Use a fresh server at the producer revision with the Nano preview checkpoint
`734979ee6f2e51b194a223139ce58b00f7a6dde2`, one B60, 16 CPU workers, no draft, and no profile override.
The launch uses `--name nano --slots 1 --context 8704 --engine-arg=--ram-max=9.795532256364822`,
`ENGINE_UNLOCKED_ARENA=1`, `NANO_BENCH=1`, `ENGINE_TOKEN_TIMING=1` and `NANO_ROUTE_COUNTS=DIR/routes.tsv`.
`DIR` is an absolute path to an empty directory shared with the client.

Run `python -m tools.route_profile_nemochonk collect DIR` against port 8080. The client adds
`temperature=0`, `stream=true` and `stream_options.include_usage=true` to each saved body.
Stop the server normally, then run `python -m tools.route_profile_nemochonk convert DIR`.
The output is `DIR/nemochonk-routing_profile.tsv`. Each expert's weight is its prompt count plus
twenty times its decode count.

SHA-256 of the calibration files:

```
4e72e2fc3f2de55991a04f1cc0d6a88a60ff6e0d0b096d84cbf84f488c6eaf8d  inputs.json
41d8fbc93eda27f573760a865d1d7ee051abb45f882053cef5cab107634380f4  calibration.jsonl
17186f540a65522706273d83bc609cdffd361beba378e0d027bad6feee32975c  routes.tsv
ea0b31481c57c63b96be459765e770633a49e305048df6dd0bd204959ee6a974  routing_profile.tsv
```

The usage log includes timestamps, so its digest identifies the original log only.
