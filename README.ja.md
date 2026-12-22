# ComfyUI-H3-Bridge

[English README](./README.md)

**MiniMax-H3** 向けに、動画Aと動画Bの中間ブリッジ生成、先頭カット追加、動画Aの末尾延長（**Video A Extend**）、ループ生成、中間リテイク生成を 1 ノードに統合した ComfyUI カスタムノードです。プレビュー再生、軽量フィルムストリップ＆ON/OFF 切替付きトリミングバー、音声波形表示、I/O 折りたたみボタン、縦リサイズ追従、参照画像・プロンプト保持、ソース実アスペクト比整合の Latent アップスケール、デフリッカー、オーバーラップ結合までをまとめて扱えます。

**Nodes 1.0 / Nodes 2.0（Frontend 1.61+）** 両対応です。

**※ このカスタムノードは Gemini を活用して作成しました。** ライセンスは **GNU General Public License v3.0 (GPL-3.0)** です（[LICENSE](./LICENSE) 参照）。

---

## v0.2.7 の主な改善点

- **Pass 2（Latent Upscale）を 2〜3 倍高速化 ＆ 逐次 Chained CCW 化**:
  - Pass 1 のガイド適用前 Conditioning から `minimax_refs` を除外（`_strip_minimax_refs`）して Pass 2 へ流用することで、2 回目の冗長な `MiniMaxH3ReferenceToVideo`（CLIP / 参照画像再エンコード）を廃止しました。
  - Pass 2 の `MiniMaxH3AddGuide` を結合 S 字クロスフェード幅に合わせた軽量 5 フレーム境界ガイドへ最適化し、高解像度 VAE エンコードと 3D Attention トークン数を大幅削減しました。
  - `<= 25GB` GPU 向け Pass 2 VRAM ガードをネイティブ `pyramid` から逐次 **Chained Context Windows（`_sample_pass2_chained_ccw`）** へ刷新し、共有メモリ溢れによる減速を解消しました。

## v0.2.6 の主な改善点

- **Pass 2 省 VRAM 化 ＆ 動画テンソルの省メモリ・ストリーミング最適化**:
  - 一時クローンした `ModelPatcher` のクリーン解放（`_release_cloned_patcher`）および Pass 2（Latent Upscale）直前の Pass 1 中間 Latent・Conditioning 早期解放を追加し、共有 GPU メモリへの VRAM 溢れによる速度低下と `Potential memory leak detected` によるフル GC ストールを解消しました。
  - 全フレーム一括の中間 `float32` 複製を廃し、事前確保 `torch.empty` バッファ＋インプレース演算＋`torch.inference_mode()` およびフェーズ境界での明示的 `del` + `gc.collect()` により、長尺動画結合時のピーク RAM を大幅に削減しました。

## v0.2.4 の主な修正点

- **`Src Audio Driven` 有効時の `MiniMaxH3AddGuide` 映像 `noise_mask` 保持修正**:
  - `a_extend` / `a_retake` / `head_b` でソース音声駆動（`Src Audio Driven`）が有効な際、Pass 1・Pass 2 ともに `MiniMaxH3AddGuide` が設定した映像ガイド側の `noise_mask` を上書きせずそのまま保持するよう修正しました。音声をロックしたまま、継ぎ目の映像連続性を維持します。

## v0.2.3 の主な新機能・改善点

- **ソース音声駆動（`Src Audio Driven`・既定 ON）**:
  - 生成区間に元動画の音声が残っている場合、その元音声を使って MiniMax-H3 を音駆動（Audio-Driven）生成できるようになりました：
    - **`a_extend`**：トリム終端（`a_end`）より後ろに残っている元音声で延長区間を駆動します。延長秒数が元音声の残り尺を超える場合は、残り尺ぶんを元音声でロックし、はみ出した末尾だけ H3 に続きを生成させるハイブリッド結合を行います。
    - **`a_retake`**：リテイク区間の元音声でリップシンク・テンポを維持したまま映像のみ再生成し、`combined_audio` には元動画 A の無劣化音声をそのまま維持します。
    - **`head_b`**：Video B の開始トリム（`b_start`）より前に残っている元音声で導入カットを駆動します（尺が長い場合は先頭のみ H3 生成するハイブリッド対応）。
  - 映像側の `noise_mask` は常に `1.0`（完全自由生成）のまま音声側のみ `0.0` ロックするため、映像の動きの硬さや飛びは発生しません。
  - 元音声が生成区間を 100% カバーしている場合は `VAEDecodeAudio` をバイパスし、元の生音声波形を無劣化・継ぎ目ゼロで出力します。
  - 右パネル最上部に **`Src Audio Driven`** トグルを追加しました（`timeline_state` 保存のため既存ワークフローの互換性を維持）。

## v0.2.2 の主な新機能・改善点

- **ソース動画の実アスペクト比 ＆ 完全等比（1/2 → 1/1）解像度整合**:
  - ソース動画の実解像度に合わせて Pass 1 解像度を自動計算し、Pass 2 の厳密な 1/2 スケール（例：`1920×1088` → Pass 1 `960×544` → Pass 2 `1920×1088`、アスペクト誤差 `0.00%`・完全 `2.000x` 等比拡大）を優先選択するように改善しました。
  - 全 5 モード（`ab` / `head_b` / `a_extend` / `a_loop` / `a_retake`）で、非等比ストレッチ由来の背景歪みと継ぎ目ズレを解消しています。
- **処理高速化・省 RAM / 省 VRAM 化**:
  - Pass 1 の Conditioning / Guide および Pass 2 参照 Conditioning の CPU LRU キャッシュを追加し、シード変更による再生成時の CLIP・ガイド再エンコードを省略します。
  - 結合処理を単一事前確保バッファ＋GPU チャンク補間に最適化し、中間フル尺コピーによるメモリ消費と待ち時間を削減しました。
  - Pass 2 アップスケール時の Pass 1 クリーン音声保護と `NestedTensor` デバイス統一を強化しました。
- **継ぎ目・ガイド処理の安定化**:
  - 生成ガイド長（`offset_frames`）と結合クロスフェード幅（5フレーム S 字カーブ）を分離し、元動画の鮮明さを維持しつつ自然な継ぎ目を実現しました。
  - Pass 2 の `MiniMaxH3AddGuide` における `up_latent` 引き継ぎ漏れを修正し、全モードの Pass 1 / Pass 2 で `offset` 未満の短いガイドを自動パディングするよう統一しました。
  - `a_retake` のフレーム数整合を境界フレーム保護付きの中央区間限定に改善しました。
  - `MiniMaxH3ReferenceToVideo` の ComfyUI V3 Autogrow（`ref_images`）対応と `hidden.unique_id` 追加による進捗バー表示の安定化を行いました。
- **フロントエンドの安定性向上**:
  - リサイズ時の波形描画・状態同期の間引き処理と、`control_after_generate` との競合防止を追加しました。

## 以前の主なアップデート（v0.2.0）

- **Video A Extend（`a_extend`）モード追加**: トリミング後の Video A の後ろを延長生成します（Video B は不要・ロック表示）。
- **フィルムストリップの軽量化 ＆ `🎞 ON / OFF` トグル**: オフスクリーン専用デコーダーと固定タイムラインキャッシュにより操作性を改善。
- **I/O スロット折りたたみボタン（`▾ I/O` / `▸ I/O`）**: 接続数バッジ付きで開閉可能（Nodes 1.0 / 2.0 両対応・複製/切替時も維持）。
- **縦リサイズ追従 ＆ アスペクト比に応じた Upscale W/H 自動入れ替え**。

---

## 対応モード

| モード | 必須動画 | 概要 |
| :--- | :--- | :--- |
| **Video A → Bridge → Video B** (`ab`) | Video A + Video B | トリミングした Video A と Video B を繋ぐ中間ブリッジを生成します。 |
| **Head Cut → Video B** (`head_b`) | Video B | Video B の先頭へ自然につながる導入カットを生成します。 |
| **Video A Extend** (`a_extend`) | Video A | トリミングした Video A の後ろを延長生成します。 |
| **Video A Loop** (`a_loop`) | Video A | Video A の末尾から先頭へ戻るループ繋ぎを生成します。 |
| **Video A Retake** (`a_retake`) | Video A | Video A の中間トリム区間のみを再生成し、元の総フレーム数・前後区間を維持したまま差し戻します（※中間範囲のみ有効、端指定時は警告表示）。 |

---

## インストール

### ComfyUI Registry / ComfyUI-Manager から導入
ComfyUI-Manager で **`ComfyUI-H3-Bridge`** を検索するか、CLI でインストールします：
```bash
comfy node registry-install comfyui-h3-bridge
```

### 手動インストール
```bash
cd ComfyUI/custom_nodes
git clone https://github.com/javawock7618/ComfyUI-H3-Bridge.git
cd ComfyUI-H3-Bridge
pip install -r requirements.txt
```
配置後、ComfyUI 本体を再起動し、ブラウザを強制リロード（`Ctrl + F5` / `Cmd + Shift + R`）してください。

サンプルワークフローは [workflows/ComfyUI-H3-Bridge-example.json](./workflows/ComfyUI-H3-Bridge-example.json) を参照してください。

---

## ライセンス

GNU General Public License v3.0 (GPL-3.0) — 詳細は [LICENSE](./LICENSE) を参照してください。
