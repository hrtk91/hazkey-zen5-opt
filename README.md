# hazkey-zen5-opt

`fcitx5-hazkey` (`hazkey-server` + Zenzai / `zenz-v3.1`) の **CPU 推論高速化 & 高負荷時フリーズ対策** のパッチ・設定・ベンチマーク記録（検証環境: AMD Ryzen AI 9 HX 370 / Zen 5×4 + Zen 5c×8）。

## 課題と原因

1. **高負荷時フリーズ（最大 1.76s スパイク）**:
   - OpenMP (`libgomp`) デフォルトのアクティブスピン待ちと、Zen 5 / Zen 5c の異種コア・L3 クラスタ跨ぎでバリア待ち（straggler）が発生。
2. **CPU 推論のボトルネック**:
   - 配布モデル `zenz-v3.1` (`Q5_K_M`, 71MB) は Zen 5 (AVX-512 VNNI) でビット展開コストが高く、`Q8_0` (100MB) の方が大幅に高速。
   - `ZenzContext.swift` が毎呼び出し `llama_batch` と `token_to_piece` バッファを確保し、`evaluate_candidate` で vocab 全体に `FixedSizeHeap` + 2 パス処理を行っていた。
   - ビルド時に `GGML_CPU_ALL_VARIANTS=ON` のため `libggml-cpu-icelake.so` が選ばれていた。

## 適用した改善

| 対策 | 内容 |
|---|---|
| **スケジューリング** | `config/hazkey-env.example`: `CPUWeight=10000` (root不要) + `taskset -c 0-3,12-15` (Zen 5 Pコア同一L3) + `OMP_WAIT_POLICY=PASSIVE` + `GOMP_SPINCOUNT=5000` |
| **コード最適化** | `patches/0001-perf-zenzai-reuse-buffers-single-pass-argmax.patch`: `llama_batch`/`pieceBuffer` 再利用、レジスタ top-3 追跡の 1 パス化、不要な `tokenize`・配列確保のスキップ |
| **ネイティブビルド** | `scripts/build.sh`: `-DGGML_NATIVE=ON -DGGML_CPU_ALL_VARIANTS=OFF -DGGML_BACKEND_DL=OFF -DGGML_OPENMP=ON` |
| **モデル量子化** | `zenzai.gguf` を `Q5_K_M` → `Q8_0` へ再量子化（`llama-quantize --allow-requantize`） |

## 実測結果

### 1. 単体 `llama_decode`（`scripts/zenz_bench.cpp`, Zen 5 固定 + `PASSIVE+spin5k`, `t=8`）

| 構成 | `full` (16+10 tok) | `inc` (KV hit) |
|---|---:|---:|
| `icelake-omp` + `Q5_K_M` | `33.70ms` | `20.52ms` |
| `native-omp` + `Q5_K_M` | `25.28ms` | `15.37ms` |
| `native-omp` + `Q8_0` | `17.73ms` | `10.77ms` |
| `native-omp` + `Q4_0` | `11.62ms` | `7.66ms` |

### 2. E2E（実コミットログ 150 件, Zen 5 固定 + `opt + native-omp`）

| モデル | サイズ | Top-1 | Top-3 | `suggest` 平均 | p95 | `convert` 平均 |
|---|---:|---:|---:|---:|---:|---:|
| `Q5_K_M`（旧） | 71MB | 40.0% | 75.3% | `56.2ms` | `79.5ms` | `15.7ms` |
| **`Q8_0`（採用）** | 100MB | **40.0%** | **75.3%** | **`37.2ms`** | **`57.7ms`** | **`14.6ms`** |
| `Q4_0` | 56MB | 39.3% | 72.7% | `36.3ms` | `57.5ms` | `16.6ms` |

### 3. 高負荷耐性（24並列ビジーループ, 5フレーズ×2回）

- Zen 5 固定 + OpenMP デフォルト（ACTIVE スピン）: `avg=125.1ms`（別試行で最大 `1763.6ms`）
- `CPUWeight=10000` + Zen 5 固定 + `PASSIVE` + `opt + native-omp`: `sug_avg=65.6ms`（旧 `orig + icelake-omp` `77.9ms` 比 **-16%**）

### 4. その他の検証結果

- `GGML_OPENMP=OFF`: Zen 5 固定 `t=8` で `inc` が悪化（`29.40ms`）のため不採用。
- `flash_attn=true` / `kv=q8_0`: 短文脈 CPU 推論では Zen 5 固定時に悪化のため不採用。
- 新 `llama.cpp`（`libggml-cpu-zen4.so`）: `Q5_K_M` が `pp16=1787 t/s`、`Q4_0` が `pp16=2219 t/s` と改善（`gpt2-small-japanese-char` は `gpt-2` プリトークナイザと同一定義。移行には Swift 側の旧 KV API 追従が必要）。

### 5. `zenz` モデル世代比較（実コミットログ 150 件, Zen 5 固定 + `opt + native-omp`）

| モデル | 構造 / サイズ | Top-1 | Top-3 | `suggest` 平均 | p95 | `convert` 平均 |
|---|---|---:|---:|---:|---:|---:|
| `v3.1-small Q8_0` | 12L d=768 / 100MB | 39.3% | 74.7% | `54.5ms` | `148.8ms` | `21.2ms` |
| `v3.2-small Q8_0` | 12L d=768 / 100MB | **48.7%** | 74.0% | `68.9ms` | `151.2ms` | `34.5ms` |
| **`v3.2-xsmall Q8_0`（採用）** | **6L d=512 / 28MB** | **45.3%** | 70.0% | **`28.7ms`** | `87.1ms` | **`15.6ms`** |
| `v3.2-xsmall Q5_K_M` | 6L d=512 / 20MB | 47.3% | 70.0% | `33.5ms` | `78.1ms` | `18.2ms` |
| **`v3.5-xsmall Q8_0`（最終採用）** | **HC4+Engram+GQA+MoE / 56MB** | **45.3%** | **72.7%** | **`11.1ms`** | **`32.5ms`** | **`6.0ms`** |

- **`zenz-v3.5-xsmall`** は `azooKey/llama.cpp` の `feat/zenz-hc4-gguf` ブランチ（`native-omp`）を Swift 無改造で `.so` 差し替えすることで動作。
- `llama-bench` 単体（Zen 5 固定 + `PASSIVE+spin5k`）では `v3.2-xsmall` 比 **4〜6 倍速**（`pp16: 17,230 t/s` / `tg10: 3,545 t/s`）。
- 当初（`v3.1-small Q5_K_M` + `icelake-omp`, `sug ~61ms`）から **E2E `suggest` 約 5.5 倍速・Top-1 +6.0%**。

## 構成

- `patches/0001-perf-zenzai-reuse-buffers-single-pass-argmax.patch` — `AzooKeyKanaKanjiConverter` (`7ka-hiira` フォーク `8b4befc`) 向けパッチ
- `config/hazkey-env.example` — `~/.config/hazkey/env` テンプレート
- `scripts/build.sh` — Podman ビルドスクリプト
- `scripts/install.sh` — `~/.local` インストールスクリプト（ラッパーに `CPUWeight` / `taskset` を組み込み）
- `scripts/zenz_bench.cpp` — `libllama.so` 直接計測ベンチマーク
