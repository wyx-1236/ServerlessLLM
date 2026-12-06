# vLLM Engine Upgrade — Code Review Map

This branch upgrades ServerlessLLM to the updated vLLM runtime stack
(Python 3.12, PyTorch 2.13.0, Transformers 5.17.0, Ray 2.48.0, vLLM 0.31.0)
with minimal diff against `main` while preserving the original Store,
scheduler, and live-migration design.

| Area | Files | Purpose |
| --- | --- | --- |
| Store vLLM plugin | `sllm_store/sllm_store/vllm_loader.py` | Single-file `vllm.general_plugins` loader (`ServerlessLLMLoader`) and `ServerlessLLMWorkerExtension` (replaces `vllm_patch/*`) |
| Store native `O_DIRECT` | `sllm_store/csrc/checkpoint/{aligned_buffer,tensor_writer,checkpoint}.cpp`, `csrc/sllm_store/model.cpp` | 4K-aligned tail flush/`ftruncate`, partition rollover padding, 4K-aligned `pread` reads, `bool`/`fp8` dtype mapping |
| Model export & Transformers | `sllm_store/sllm_store/{cli,transformers}.py`, `sllm_store/examples/save_vllm_model.py`, `sllm/{model_downloader,store_manager}.py` | Export via `worker_extension_cls` + `collective_rpc`, `--torch-dtype auto`, `from_config(..., dtype=...)`, `/register` skips GPU reservation when vLLM export already exists |
| vLLM backend & SSE | `sllm/backends/vllm_backend.py`, `sllm/app_lib.py` | Updated `AsyncEngineArgs`/abort/shutdown lifecycle, active request cleanup, optional `stream=True` SSE, Figure 4 `resume_generate` |
| Live migration & control | `sllm/routers/{migration_router,roundrobin_router}.py`, `controller.py`, `store_manager.py`, `inference_instance.py`, `utils.py`, `transformers_backend.py` | Fix `ready_inference_instances`/`await`, `migrating` gate, `shutdown(migrating=True)`, router delete cleanup (`shutdown()` stops/awaits loops, aborts in-flight migrations, releases queued/in-flight requests and late allocations, discards instances still starting; LoRA error slot release; `MigrationRouter` accepts controller LoRA args and logs SSE stream resume), Transformers 5 cache fix |
| Packaging & tests | `setup.py`, `pyproject.toml`, `sllm_store/{setup.py,pyproject.toml}`, `requirements*.txt`, `Dockerfile`, `.github/workflows/`, `tests/backend_test/vllm_backend_test.py`, `tests/router_test/roundrobin_router_test.py`, `tests/store_manager_test/store_manager_download_test.py` | Python 3.12 bounds, plugin entry point, dependency pins, CI/Docker cleanup, CPU router/store/backend unit tests (`16 passed`) |

## Validation status

- **Stage 1 (0-GPU Linux checks on `192.168.5.188`)**: Verified C++ `O_DIRECT`
  unaligned tail write/`ftruncate` and 4K `pread`, full CMake build of `_C` and
  `_checkpoint_store`, `vllm_loader` CPU tests, `vllm_backend_test.py`, FastAPI
  `stream=True` SSE contract, and 0-GPU Ray Figure 4 live migration.
- **Stage 2 (Real A100 GPU qualification on `192.168.5.188`, GPUs `0,1`, commit `6bd5d35`, `Qwen/Qwen3-0.6B` `dtype="auto"`)**: Passed router/store/backend CPU unit tests (`16 passed`), `TP=1` Store export/offline parity (`max_top5_logprob_diff=0.000000`), HTTP/SSE (`chunks=25`), 4-request concurrency, mid-stream abort recovery, `/delete` zero-respawn cleanup, `TP=2` dual-GPU export/parity (`max_top5_logprob_diff=0.000000`), 2-GPU Figure 4 live migration + `_cleanup_target()` rollback (`concurrent ×2` with both `Resuming request` and `Resuming stream` markers, plus single-request SSE and non-stream runs each matching un-migrated `batch=1` baselines across `3584` tokens), `register-while-busy` (`1.016s` fast path), and `delete-during-migration` cleanup (`21.883s`, `0` leftover actors, `0` GPU compute apps).
- **Stage 3 (Pending GPU approval)**: CrossPool `xbench` baseline runs and paper performance/latency reproduction.
