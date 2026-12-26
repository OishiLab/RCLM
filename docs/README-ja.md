![Cover](../media/Cover.png)

# RCLM

**言語**: [English](../README.md) | [日本語 (Japanese)](README-ja.md)

![Python 3.11+](https://img.shields.io/badge/Python-3.11+-brightgreen.svg)
[![Under review](https://img.shields.io/badge/Status-Under%20review-orange.svg)](#)

**RCLM: Region-Conditioned Longitudinal Morphing**<br>
ベースライン T1 から被験者固有の将来脳 MRI をシミュレーションします。

---

## 概要

RCLM は **推論専用** パッケージです。skull-stripped なベースライン T1 と臨床条件（性別・年齢・経過年数、任意で ROI 体積変化率）から、潜在変形場を介して将来の脳 MRI を予測します。

利用の流れ:

1. T1 を skull-strip する（推奨: [OpenMAP-T1](https://github.com/OishiLab/OpenMAP-T1)）
2. 必要なら `src/register.py` または `--register` で MNI（`template/MNI_FULL.nii.gz`）へ登録する
3. 重みを `model/` に置く（`rclm.pth`, `args.json`）
4. `--sex` / `--age` / `--years`（任意で `--vcr-*`）を指定して `src/inference.py` を実行する
5. 出力フォルダにシミュレーション結果の将来 MRI が書き出される

### 入力要件

RCLM の利用には **skull-stripped** された T1 強調 MRI が必要です。skull stripping（および関連前処理）には [**OpenMAP-T1**](https://github.com/OishiLab/OpenMAP-T1) の利用を推奨します。

サンプル画像は同梱していません。ご自身の NIfTI を `input/` に置いてください。被験者画像を誤ってコミットしないよう、`input/` の中身は Git の対象外にしています。

また、画像は MNI テンプレート（`template/MNI_FULL.nii.gz`）への位置合わせが必要です。ネイティブ空間の入力には registration が必要ですが、本リポジトリでは ANTsPy **TRSAA** による登録コード（`src/register.py` / `--register`）を提供しています。

---

## 動作要件

- **Python 3.11 以降**
- **PyTorch 2.2 以降**（`uv sync` で自動インストール。pip 利用時は別途）
- nibabel, numpy, scipy, tqdm
- **任意**: [ANTsPy](https://github.com/ANTsX/ANTsPy)（`antspyx`）— MNI 登録用

---

## インストール

### uv（推奨）

```bash
# macOS / Linux
curl -LsSf https://astral.sh/uv/install.sh | sh

cd RCLM
uv sync
```

MNI 登録（ANTsPy）を使う場合:

```bash
uv sync --extra register
```

### pip（代替）

```bash
python -m venv .venv
source .venv/bin/activate
# https://pytorch.org/
pip install -r requirements.txt
pip install torch
pip install "antspyx>=0.6.3"   # 登録用（任意）
```

### モデル / テンプレート配置

```
model/
  rclm.pth         # 学習済み重み（1 mm, 160×192×160; epoch 13）
  args.json        # 推論用ハイパーパラメータ

template/
  MNI_FULL.nii.gz  # MNI テンプレート（登録時に必須）
```

---

## Usage

`--sex` / `--age` / `--years` は **必須** です。`--vcr-*` を付けない場合は VCR なし（変化率 0・フラグ 0）で動きます。VCR ありにするには **4 つすべての** `--vcr-*` が必要です。

```bash
uv run python src/inference.py -i input -o output -m model \
  --sex F --age 70 --years 5
```

### 出力

- `*_rclm_<年数>y_{vcr,novcr}.nii.gz`: シミュレーションした将来 MRI（輝度は 0〜1 に正規化）
- `*.json`: 条件ベクトル、モデル設定、変形場のヤコビアン統計。`fold_fraction` は det J ≤ 0 のセルの割合です。小さい値ですが、0 は保証されません。

### 条件ベクトル

| Index | 内容 |
|------:|------|
| 0 | 性別（`F=0` / `M=1`） |
| 1 | 年齢 / 100 |
| 2 | 経過年数 / `max_delta_years`（学習時 ≈ 14.54） |
| 3–6 | LateralVentricle, Amyg, Hippo, SylvianFissureExt の ICV 相対体積変化率 |
| 7 | VCR 利用フラグ（使うとき `1`、使わないとき `0`） |

体積変化率（VCR）:

$$
r = \frac{v_{\mathrm{target}} - v_{\mathrm{source}}}{\max(|v_{\mathrm{source}}|, \varepsilon)}
$$

ここで $v$ は ICV 正規化相対体積です。シミュレーションでは ICV を一定と仮定するため、VCR はベースラインの ROI 体積に対する変化率に等しくなります。各 `--vcr-*` は `--years` 分の **総変化率**（年次ではありません）。VCR ありで動かすには **4 つすべての** `--vcr-*` が必要です。すべて省略すると VCR なしで実行します。

### 体積変化率（VCR）

**全 ROI を指定**（VCR ありにする場合は必須）:

```bash
uv run python src/inference.py -i input -o output -m model \
  --sex F --age 70 --years 5 \
  --vcr-lateral-ventricle 0.2 \
  --vcr-amyg -0.05 \
  --vcr-hippo -0.04 \
  --vcr-sylvian 0.15
```

**VCR を無効化**（すべての `--vcr-*` を省略、または `--no-roi-change`）:

```bash
uv run python src/inference.py -i input -o output -m model \
  --sex F --age 70 --years 5 --no-roi-change
```

### MNI 登録（ANTsPy TRSAA）

`trsaa` は ANTsPy の `type_of_transform="TRSAA"` に対応します
（Translation → Rigid → Similarity → Affine → Affine）。

```bash
uv sync --extra register

# 登録のみ
uv run python src/register.py -i input_native -o output

# 登録してから RCLM
uv run python src/inference.py -i input_native -o output -m model \
  --sex F --age 70 --years 5 --register
```

登録用の追加オプション: `-t` / `--mni`, `--reg-iterations`, `--save-transforms`, `--verbose`。

---

## 変更履歴

### 0.2.0

- 学習済み重みを更新しました。ヤコビアンの折り畳みへの罰則を加え、`max_vel = 2.0`（以前は 1.0）で再学習しています。**0.1.0 とは結果が変わります。**
- 入力画像とモデルのグリッドで撮像範囲が異なる場合（224³ の入力など）に、変形場の位置がずれる不具合を修正しました。出力サイズに引き伸ばす代わりに、画像の affine に基づいて再サンプリングします。
- 出力 JSON にヤコビアン統計を記録します。

---

## CLI リファレンス

### `src/inference.py`

| 引数 | 説明 |
|------|------|
| `-i` | 入力フォルダ、または単一 NIfTI |
| `-o` | 出力フォルダ |
| `-m` | モデルフォルダ（`rclm.pth`, `args.json`） |
| `--sex` | 性別 `F`/`M` または `0`/`1`（**必須**） |
| `--age` | ベースライン年齢（**必須**） |
| `--years` | シミュレーション先までの経過年数（**必須**） |
| `--vcr-lateral-ventricle` | LateralVentricle の総 VCR（VCR ありには 4 つすべて必須） |
| `--vcr-amyg` | Amyg の総 VCR |
| `--vcr-hippo` | Hippo の総 VCR |
| `--vcr-sylvian` | SylvianFissureExt の総 VCR |
| `--no-roi-change` | VCR 条件を無効化 |
| `--register` | 推論前に MNI へ TRSAA 登録 |
| `--mni` | `--register` 用テンプレート（省略時: `template/MNI_FULL.nii.gz`） |
| `--save-disp` | 変位場 `*_disp.npy` も保存。出力グリッド上のボクセル変位 `(1, 3, D, H, W)`（チャネルは配列の最後・中央・最初の軸の順） |
| `--device` | `cuda` / `mps` / `cpu`（省略時は自動） |
| `--output-voxel-size X Y Z` | 出力解像度 mm（デフォルト `1 1 1`） |

### `src/register.py`

| 引数 | 説明 |
|------|------|
| `-i` | 入力フォルダ、または単一 NIfTI |
| `-o` | 出力フォルダ |
| `-t` / `--mni` | MNI テンプレートを明示指定（省略時: `template/MNI_FULL.nii.gz`） |
| `--template-dir` | `MNI_FULL.nii.gz` があるフォルダ（デフォルト: `template/`） |
| `--reg-iterations A B C` | TRSAA の `reg_iterations`（デフォルト: `40 20 0`） |
| `--save-transforms` | ANTs の forward transform も保存 |
| `--verbose` | ANTs の詳細ログ |
