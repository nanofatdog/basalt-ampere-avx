#!/bin/sh
# Basalt-Ampere v0.7.2 (sm_86 GPU main support) + AVX-only CPU port (2026-12-17)
# Base: dunkman/Basalt-Ampere branch ampere-sm86 (a9e0d93, v0.7.2-ampere.1)
# AVX-only CPU floor: labastov/basalt-avx v0.7.3 patch, ported (commit cfb267b47)
cd /root/engines/Basalt-Ampere || exit 1
exec ./bin/basalt serve \
  /root/models/IQ3_XXS/Swift-Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-abliterated-th-wisp35-Ada.basalt \
  --kv int8 \
  --max-context 524288 \
  --max-running 2 \
  --gpu 0,1 --gpu-mode peer \
  --ple-io ram \
  --ram-reserve-mib 16384 \
  --prompt-cache 16 \
  --conversation-cache-mib 16384 \
  --conversation-cache-slots 24 \
  --conversation-cache-disk-mib 32768 \
  --conversation-cache-min-tokens 0 \
  --conversation-cache-dir /root/engines/Basalt-Ampere/basalt-conversations/ \
  --thinking-loop-tokens 64 \
  --reasoning-budget-tokens 8192 \
  --repetition-penalty 1.05 \
  --penalty-last-n 1024 \
  --vision dynamic \
  --drafter dflash2 \
  --spec 8 \
  --host 0.0.0.0 --port 8080 \
  --api-key 1234
