# ComfyUI-H3-Bridge

[English README](./README.md)

**MiniMax-H3** 向けに、動画Aと動画Bの中間ブリッジ生成、先頭カット追加、動画Aの末尾延長（**Video A Extend**）、ループ生成、中間リテイク生成を 1 ノードに統合した ComfyUI カスタムノードです。プレビュー再生、軽量フィルムストリップ＆ON/OFF 切替付きトリミングバー、音声波形表示、I/O 折りたたみボタン、縦リサイズ追従、参照画像・プロンプト保持、アスペクト比連動の Latent アップスケール、デフリッカー、オーバーラップ結合までをまとめて扱えます。

**Nodes 1.0 / Nodes 2.0** 両対応です。

> **※ このカスタムノードは Gemini を活用して作成しました。** ライセンスは **GNU General Public License v3.0 (GPL-3.0)** です（[LICENSE](LICENSE) 参照）。

---

## v0.2.0 の主な新機能・改善点

- **Video A Extend（`a_extend`）モード追加**: `Head Cut -> Video B` の逆パターンとして、トリミング後の Video A の後ろを延長生成します（Video B は不要・ロック表示）。
- **フィルムストリップの軽量化 ＆ `🎞 ON / OFF` トグル**: サムネイル専用のオフスクリーン `<video>` デコーダーと動画全体の固定タイムラインキャッシュを採用し、トリミング操作時のカクつき・再デコードを解消しました。トリムバー上部の `🎞 ON / OFF` ボタンでサムネイル表示自体を切り替えられます（状態保存対応）。
- **I/O スロット折りたたみボタン（`▾ I/O` / `▸ I/O`）**: 接続数バッジ（例: `(4→2)`）付きで入出力スロットを開閉できます。Nodes 1.0 / 2.0 両対応で、複製や別ワークフロー切替を行っても状態と配線が維持されます。
- **縦リサイズ追従対応**: ノードを縦に広げたときに内部のプレビュー領域が自動で追従するよう改善しました（Nodes 1.0 / Nodes 2.0 Frontend 1.61+ 両対応）。
- **アスペクト比に応じた `Upscale W / H` 自動入れ替え**: `Aspect Ratio` を縦長（`9:16` / `3:4`）と横長（`16:9` / `4:3` / `21:9`）の間で切り替えると、`Upscale W` と `Upscale H` を自動で入れ替えます（実行時のバックエンド側にも自動補正を搭載）。

---

## ブリッジモードと結合順序

- **`ab`（動画A → ブリッジ → 動画B）**: 動画A末尾と動画B先頭をガイドにしてブリッジを生成し、`動画A → 生成ブリッジ → 動画B` の順でオーバーラップ結合します。
  ![Mode AB](assets/mode_ab.png)
- **`head_b`（先頭カット追加 → 動画B）**: 動画Aをロックし、動画Bの冒頭へつながる先頭カットを生成して `生成カット → 動画B` の順でオーバーラップ結合します。
  ![Mode Head B](assets/mode_head_b.png)
- **`a_extend`（動画A延長 — 動画A → 延長）**: 動画Bをロックし、トリミング後の動画A末尾の `overlap_offset` フレーム＆音声のみを先頭ガイドとして生成し、`動画A → 生成延長` の順でオーバーラップ結合します。
- **`a_loop`（動画Aループ）**: 動画Bをロックし、動画A末尾を先頭ガイド・動画A先頭を末尾ガイドにして生成します。結合時は生成末尾のオフセット分を削って `動画A + 生成ブリッジ` をオーバーラップ結合するため、リピート再生時に先頭へ自然につながります。
  ![Mode A Loop](assets/mode_a_loop.png)
- **`a_retake`（動画Aリテイク）**: 動画Bをロックし、動画Aのトリミング範囲を基準に前半（`[0, a_start]`）・リテイク生成対象（`[a_start, a_end]`）・後半（`[a_end, 1]`）へ分割して再生成・結合します。出力フレーム数と音声長は元の動画Aに合わせて整列されます。
  - **中間範囲の指定が必須**: 前半・後半の両方が残る範囲（`a_start > 0` かつ `a_end < 1`）を指定してください。端まで選択されている場合はリアルタイムで警告（`Warning: Retake requires interior trim`）が表示され、安全に停止します。
  ![Mode A Retake](assets/mode_a_retake.png)

---

## 画面構成と各エリアの役割

1. **上部ソケット（入出力）**
   - **入力（Inputs）**: `model`（`MODEL`）、`clip`（`CLIP`）、`vae_video`（`VAE`）、`vae_audio`（`VAE`）、任意の `prompt_input`（`STRING`）、任意の `latent_upscale_model`（`LATENT_UPSCALE_MODEL`）、任意の `optical_flow_model`（`*`）。
   - **出力（Outputs）**: `cut_image`（`IMAGE`）、`cut_audio`（`AUDIO`）、`combined_image`（`IMAGE`）、`combined_audio`（`AUDIO`）、`fps`（`FLOAT`）。
2. **左カラム（タイムライン・トリミングバー・波形・参照画像・プロンプト）**
   - **上部ステータス＆モードバー**: `▾ I/O` 折りたたみボタン、A・Bridge（または Extend）・B の有効時間表示、5つのモード選択ボタン（`ab` / `head_b` / `a_extend` / `a_loop` / `a_retake`）、処理ステージ連動プログレスバー（`0%`〜`100%`）。
   - **Video A / Bridge / Video B トラック行**:
     - **Video A / Video B スロット**: ドラッグ＆ドロップまたはフォルダボタンから動画を読み込みます。プレビュー下に専用トリミングバーがあり、`🎞 ON / OFF` トグル、`-` / `1.0x` / `+` ズーム、左右ハンドルドラッグ（`Shift + クリック` で近い端を移動）、再生・シーク・ミュート・音量操作を備えています。
     - **Bridge / Extend スロット**: 生成尺（秒）をスライダーまたはクリック数値入力で指定します。
   - **音声波形セクション（AUDIO WAVEFORM）**: Video A と Video B の音声波形・トリミング有効区間・ブリッジ位置を表示します。
   - **参照画像セクション（REFERENCE IMAGES `REF 0`〜`REF 3`）**: 任意の参照画像を最大4枚まで登録でき、ドロップ・フォルダ選択・クリア（`×`）・ドラッグ並び替えに対応します。
   - **プロンプトセクション（PROMPT）**: 複数行プロンプト入力欄と、`prompt_input`（`STRING`）の接続状態切替ボタンを備えています。
3. **右カラム（SAMPLER & UPSCALE パネル）**
   - `overlap_offset`（`5` / `22` / `39` / `56`）、`aspect_ratio`、`megapixels`、`sampler_name`、`scheduler`、`steps`、`cfg`、`noise_seed`（実行後シード更新モード：Fixed / +1 / -1 / Randomize）、`ref_image_size`、`enable_latent_upscale`、`latent_upscale_steps`、`upscale_width`、`upscale_height`（アスペクト比連動スワップ対応）、`enable_deflicker`、`deflicker_strength`、`fps`、および `Compact` / `Expand` 切替を配置しています。

---

## プログレス表示の流れ

- `Conditioning...`（15%）: 素材・ガイド読み込みと条件付け準備
- `Sampling...`（40%〜65%）: サンプリング実行
- `Upscaling...`（65%）: `enable_latent_upscale` 有効時の Latent アップスケール
- `VAE decoding...`（82%）: 映像・音声 Latent の VAE デコードとリサイズ
- `Deflickering...`（91%）: `enable_deflicker` 有効時のデフリッカー処理
- `Combining timeline...`（94%）: モードに応じたオーバーラップ結合
- `Completed`（100%）: 処理完了

---

## 依存モデル未接続時の挙動

- `latent_upscale_model` が未接続の場合、`enable_latent_upscale` が有効でもアップスケール処理をスキップしてベース解像度のまま継続します。
- `optical_flow_model` が未接続の場合、`enable_deflicker` が有効でも停止せず、内蔵の簡易輝度平滑化・フレームブレンドへフォールバックします。

---

## 導入手順

1. `ComfyUI/custom_nodes/` に `ComfyUI-H3-Bridge` を配置します：
   ```bash
   cd ComfyUI/custom_nodes
   git clone https://github.com/javawock7618/ComfyUI-H3-Bridge.git
   ```
2. 必要に応じて依存パッケージをインストールします：
   ```bash
   pip install -r ComfyUI-H3-Bridge/requirements.txt
   ```
3. ComfyUI を再起動し、ブラウザを強制リロード（`Ctrl + F5` / `Cmd + Shift + R`）します。
4. サンプルワークフローは [workflows/ComfyUI-H3-Bridge-example.json](workflows/ComfyUI-H3-Bridge-example.json) を参照してください。

---

## ライセンス

GNU General Public License v3.0（GPL-3.0）— [LICENSE](LICENSE) を参照してください。
