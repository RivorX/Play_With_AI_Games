# Model checkpoints and inference warmup

The `.pt` checkpoint saves learned model weights and their `model_spec`. It can be loaded by UCI or tournament workers without changing the model's quality. Warmup is runtime preparation: it runs a prediction and discards the result. It does not update weights, BatchNorm statistics, or search targets.

## UCI

Run `python .\chess\scripts\uci_engine.py --warmup` to opt into one batch-1 prediction on the current board before the first `readyok`. The warmup uses the same model, input encoder and autocast setting as subsequent predictions. Its input is channels-last FP16 for CUDA MCTS, matching the searcher's stored input; it is FP32 for CPU or network-only play. It follows the `UseMCTS` setting at warmup time, so toggling that option later may leave the alternate input-dtype path cold. It is disabled by default, and repeated `isready` commands do not repeat it. It primes the eager forward path only; it does not run MCTS, compile the network, or capture CUDA Graphs. If the requested warmup fails, the engine reports a UCI `info string`, exits with an error, and does not send `readyok`.

## Central inference

Central inference compiles and warms its configured batch buckets during model loading when the `central_inference.use_compile` path succeeds. Compiled kernels use the project cache under `chess/.cache/torch_compile/`, keyed by the Python/PyTorch/CUDA/GPU environment. The model wrapper, GPU allocations and model weights still load into each process.

For central eager inference, set `central_inference.eager_warmup_on_load: true` to run one discarded batch-1 forward over a zero input after model loading and inference folding. This CUDA-only option adds work to startup and is `false` by default. CPU central inference ignores it. A failed requested warmup fails the model-load transaction instead of reporting the model ready. When CUDA Graph inference is enabled, this eager warmup only primes an ordinary eager call. Graph capture still starts after requests reach its configured hot batch shapes and observation threshold; graph objects are bound to the live CUDA process and are rebuilt after restart or model reload.

Use warmup when the process will stay alive long enough to recover its startup cost. A tournament that launches a fresh engine for every game pays that cost each time; a shared central server can amortize it across games. Warming changes when the first inference is paid for, not the network outputs or playing strength.
