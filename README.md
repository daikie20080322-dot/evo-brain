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
git clone https://github.com /daikie20080322-dot/evo-brain.git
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

※ポートフォリオとして提出・公開する際は、本リポジトリのURLを引用元（ベースライブラリ）として明記していただけると嬉しいです。

---

## 📄 ライセンス

[MIT License](LICENSE)
