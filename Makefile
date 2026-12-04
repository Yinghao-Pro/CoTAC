.DEFAULT_GOAL := help

DATASET  ?= streamingbench
SUBSET   ?= all
GPU      ?= 0,1,2
CHUNKS   ?= 3
KV_SIZE  ?= 6000
WORKERS  ?= 8
LIMIT    ?=
VIDEO    ?=

.PHONY: help check priors eval-llava eval-qwen3 bench

help: ## Show available CoTAC commands
	@echo ""
	@echo "  CoTAC — Quick Command Reference"
	@echo "  ─────────────────────────────────────────────────────────────"
	@grep -E '^[a-zA-Z0-9_-]+:.*?## .*$$' $(MAKEFILE_LIST) | \
		awk 'BEGIN {FS = ":.*?## "}; {printf "  make %-14s %s\n", $$1, $$2}'
	@echo ""
	@echo "  Common overrides: DATASET=... GPU=0,1 CHUNKS=2 KV_SIZE=6000 LIMIT=10"
	@echo ""

check: ## Syntax-check all shell scripts and Python modules
	@bash -n config.sh scripts/run_eval.sh scripts/extract_priors.sh scripts/bench_efficiency.sh
	@python3 -c "import py_compile, pathlib; [py_compile.compile(str(p), doraise=True) for p in pathlib.Path('.').rglob('*.py') if not any(x in {'LLaVA-NeXT','data','logs','results','prior_maps','cache','__pycache__','.claude'} for x in p.parts)]; print('All Python & shell checks passed.')"

priors: ## Extract NVDEC codec priors (DATASET=streamingbench|videomme|ovobench|egoschema|mvbench)
	DATASET=$(DATASET) $(if $(filter videomme,$(DATASET)),SUBSET=$(SUBSET)) GPU=$(GPU) WORKERS=$(WORKERS) bash scripts/extract_priors.sh

eval-llava: ## Evaluate LLaVA-OneVision-7B + CoTAC
	MODEL=llava_ov_7b DATASET=$(DATASET) $(if $(filter videomme,$(DATASET)),VIDEOMME_SUBSET=$(SUBSET)) GPU=$(GPU) CHUNKS=$(CHUNKS) KV_SIZE=$(KV_SIZE) $(if $(LIMIT),LIMIT=$(LIMIT)) bash scripts/run_eval.sh

eval-qwen3: ## Evaluate Qwen3-VL-8B + CoTAC
	MODEL=qwen3_vl_8b DATASET=$(DATASET) $(if $(filter videomme,$(DATASET)),VIDEOMME_SUBSET=$(SUBSET)) GPU=$(GPU) CHUNKS=$(CHUNKS) KV_SIZE=$(KV_SIZE) $(if $(LIMIT),LIMIT=$(LIMIT)) bash scripts/run_eval.sh

bench: ## Run synchronized efficiency benchmark (pass VIDEO=path/to/video.mp4)
	@test -n "$(VIDEO)" || (echo "Error: pass VIDEO=/path/to/video.mp4" >&2; exit 1)
	GPU=$(GPU) bash scripts/bench_efficiency.sh --video "$(VIDEO)"
