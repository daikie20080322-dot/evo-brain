# evo-brain 🧠⚡

Rust製の超軽量・並列対応な**神経進化（遺伝的アルゴリズム × カリキュラム学習）**エンジンです。
ゲームAIや自律エージェントの学習を、外部の重厚な機械学習フレームワークなしで高速に実行できるように設計されています。

## ✨ 主な特徴

* **高速・ゼロアロケーション設計（Const Generics活用）**
  ニューラルネットワークの層構成・重み配列をコンパイル時の定数ジェネリクス（`NeuralBrain<IN, HIDDEN, OUT, WEIGHTS>`）で固定長配列として確保するため、推論時のヒープアロケーションが発生しません。
* **全CPUコアを活用した並列評価（`rayon`）**
  世代ごとの個体群（Population）の適応度評価を `rayon` により自動並列化し、学習を高速に回せます。
* **カリキュラム学習（Curriculum Learning）対応**
  `CurriculumStage` トレイトを実装するだけで、「移動 → 固定標的への射撃 → 偏差射撃」のように段階的に難易度を上げながら学習させることができます。
* **学習データの永続化・外部連携**
  学習済みの重みデータ（`champion` / `challenger`）をシンプルなテキスト形式で保存・読み込み可能で、C++（Siv3Dなど）や他のゲームエンジンへの移植も容易です。

---

## 🚀 サンプルの実行方法

付属のサンプル（`examples/shooter.rs`）では、2DシューティングのAIエージェントが3段階のカリキュラムを通じて「移動」「固定射撃」「動く的への偏差射撃」を自律学習します。

### 1. リポジトリのクローン
```bash
git clone https://github.com/daikie20080322-dot/evo-brain.git
cd evo-brain
```

### 2. 学習サンプルの実行（リリースビルド推奨）
並列計算の速度を最大限に引き出すため、`--release` オプションを付けて実行してください。
```bash
cargo run --example shooter --release
```
実行が完了すると、学習済みの重みパラメータが `ai_memory_v5.txt` に出力されます。

### 3. ユニットテストの実行
```bash
cargo test
```

---

## 💻 基本的な使い方

`CurriculumStage` トレイトを実装し、`EvolutionTrainer` に渡すだけで独自の環境を学習させられます。

```rust
use evo_brain::{CurriculumStage, EvolutionTrainer, NeuralBrain};

// 層構成: 入力18 -> 中間24 -> 中間24 -> 出力5 (重み総数 = 1181)
type MyBrain = NeuralBrain<18, 24, 5, 1181>;

struct MyStage;

impl CurriculumStage<18, 24, 5, 1181> for MyStage {
    fn name(&self) -> &str {
        "基本タスク"
    }

    fn evaluate(&self, brain: &mut MyBrain) -> f64 {
        let input = [0.0; 18];
        let output = brain.think(&input, false);
        // 環境をシミュレートしてスコアを返す
        output.iter().sum()
    }
}

fn main() {
    let stages = vec![MyStage];
    // 個体数32でトレーナーを初期化
    let mut trainer = EvolutionTrainer::<18, 24, 5, 1181>::new(32);

    for _ in 0..100 {
        trainer.step_generation(&stages);
    }

    trainer.save_memory("trained_weights.txt").unwrap();
}
```

---

## 🎓 就活生・学生の方へ（ポートフォリオ利用について）

本リポジトリのコードや学習済みモデルは、**就職活動やインターンシップ選考におけるポートフォリオ（作品制作・技術デモ）のベースとして自由にご活用いただけます！**

* **活用例**：
  * 学習済みモデル（`ai_memory_v5.txt`）を読み込んで動く2D/3Dゲームやビジュアライザの制作
  * 独自のタスク（迷路探索、レースAI、物理演算バランス制御など）用の `CurriculumStage` 実装
  * 遺伝的アルゴリズムの選択・突然変異ロジックの改良実験
  ## 🤖 生成AI（ChatGPT / Claude / Cursor等）を使った独自環境の自動生成

Rustの記述に慣れていない場合でも、以下のプロンプトをそのまま生成AIに貼り付け、`[ここに作りたいゲームの仕様を記述]` の部分だけを書き換えることで、コンパイルエラーのない学習コードを即座に生成できます。

### コピペ用プロンプト

```text
あなたはRustおよび強化学習・神経進化（Neuroevolution）のエキスパートです。
提供された `evo-brain` クレートの仕様およびリファレンス実装（`examples/shooter.rs`）に厳密に従い、指定されたタスクを学習するための単一ファイルのRustコード（`examples/custom_game.rs` 想定）を生成してください。

# 1. ライブラリ仕様と厳密な制約（遵守必須）
- 使用クレート:
  - `evo_brain::{CurriculumStage, EvolutionTrainer, NeuralBrain}`
  - `rand::Rng`
- ニューラルネットワークの型定義:
  - `NeuralBrain<const IN: usize, const HIDDEN: usize, const OUT: usize, const WEIGHTS: usize>`
  - **重要（WEIGHTSの厳密な計算式）**: ネットワークは「入力層(IN) -> 中間層1(HIDDEN) -> 中間層2(HIDDEN) -> 出力層(OUT)」の3層全結合（バイアス付き）です。`WEIGHTS` は必ず以下の数式と完全に一致するコンパイル時定数にしてください（1でもズレるとコンパイルエラーになります）。
    `WEIGHTS = (IN * HIDDEN + HIDDEN) + (HIDDEN * HIDDEN + HIDDEN) + (HIDDEN * OUT + OUT)`
- 推論メソッドのシグネチャ:
  - `brain.think(&input, false)`
  - 引数1: `&[f64; IN]` （すべての要素を概ね `-1.0 ~ 1.0` または `0.0 ~ 1.0` に正規化すること）
  - 引数2: `bool` （評価時は `false` を指定）
  - 戻り値: `[f64; OUT]` （各要素は `tanh` 活性化関数を通った `-1.0 ~ 1.0` の値）
- トレイト実装:
  - `impl CurriculumStage<IN, HIDDEN, OUT, WEIGHTS> for YourStageEnum`
  - `fn name(&self) -> &str`
  - `fn evaluate(&self, brain: &mut NeuralBrain<IN, HIDDEN, OUT, WEIGHTS>) -> f64`
    - 注意: `evaluate` は `rayon` によりマルチスレッドで並列実行されます。外部の可変状態（`static mut` 等）を参照せず、メソッド内で完結するローカルなシミュレーション環境を構築してください。
    - 乱数が必要な場合は `evaluate` 内で `let mut rng = rand::thread_rng();` を生成し、複数試行（例: 5エピソード）の平均スコアを返すことで評価の分散を抑えてください。
- トレーナーの操作メソッド:
  - `let mut trainer = EvolutionTrainer::<IN, HIDDEN, OUT, WEIGHTS>::new(population_size);`
  - `trainer.step_generation(&stages);`
  - `trainer.generation` (`usize`), `trainer.current_stage_idx` (`usize`), `trainer.best_score` (`f64`)
  - `trainer.next_stage(stages.len());`
  - `trainer.save_memory("custom_memory.txt").expect("save failed");`

# 2. コード品質・実装ルール
- 外部クレートは `evo_brain` と `rand` のみを使用し、標準ライブラリ（`std`）のみで物理演算やベクトル計算を実装すること（外部のゲームエンジンや数学クレートは使わないこと）。
- メモリ安全性と高速性を確保するため、シミュレーションループ内での不要なヒープアロケーション（毎フレームの `Vec::new()` 等）を極力避けること。
- 報酬設計（`evaluate` の戻り値）は、単なるスパース報酬（ゴール時のみ加点）ではなく、AIが学習の糸口を掴めるよう「目標への接近度」「生存時間」「ペナルティ（壁衝突・無駄な動き）」を組み合わせた連続的なシェーピング報酬（Reward Shaping）を設計すること。
- 省略（`// ...` や `todo!()`）を一切含めず、`cargo run --example custom_game --release` でそのままコンパイル・実行可能な完全なコードを出力すること。

# 3. 今回作成したい学習タスクの仕様
[ここに作りたいゲームの仕様を記述してください]
（例：2Dのカーレースゲーム。コースの壁にぶつからないように周回し、前方5方向の距離センサーと現在速度を入力として、ハンドル操作とアクセル・ブレーキを出力する。ステージ1は直線コース、ステージ2はカーブを含むコースの2段階カリキュラムにしたい。）
```

※ポートフォリオとして提出・公開する際は、本リポジトリのURLを引用元（ベースライブラリ）として明記していただけると嬉しいです。

---

## 📄 ライセンス

[MIT License](LICENSE)
