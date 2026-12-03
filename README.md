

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
## 💡プログラミングが苦手な方・文系の方へ
このページには専門用語やコードがたくさん書かれていますが、あなたが中身を理解する必要はありません！
このページのURL（または全文）をコピーして、ChatGPTやClaudeに「このツールを使って、〇〇なゲームAIを作る手順とコードを教えて」と丸投げするだけで動かせます。

また、専門用語やコードの理解は不要です。ページのURLや全文をChatGPT・Claudeにコピー＆ペーストするだけで進められます。

> **📋 AIへの丸投げテンプレ（コピペ用）**
> ```text
> https://github.com/daikie20080322-dot/evo-brain
> このリポジトリの仕様を使って、「〇〇（例：2Dのカーレースゲーム）」のAIを学習させるRustコードと、Unityなどで動かす手順をゼロから教えてください。
> ```

※エラーが発生した際も、そのままAIに貼り付けて質問できます。

## 🛠️ 事前準備（PCにRustを入れるだけ）

AIが作成した学習コードをPCで実行するには、プログラミング言語 **Rust** の環境が必要です（無料）。

1. [Rust公式サイト](https://rust-lang.org) からインストーラーをダウンロードし実行します。
2. 画面の指示に沿ってインストールを完了させます（エラー時はAIにログを貼り付けて解消してください）。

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
## 🎮 ゲームエンジン（Unity / Siv3D）への組み込み方法

Rust側で学習して出力されたテキストファイル（`ai_memory_v5.txt` など）は、極めてシンプルな数値リストであるため、**外部ライブラリなしでどんなゲームエンジンにも数十行のコードで組み込めます**。

### 1. C#（Unity）用 コピペ推論クラス (`EvoBrainInference.cs`)

Unityのプロジェクト内に以下のスクリプトを作成し、`StreamingAssets` フォルダなどに置いた重みファイルを読み込むだけでAIが動きます。

```csharp
using System;
using System.IO;
using UnityEngine;

public class EvoBrainInference
{
    public readonly int InSize;
    public readonly int HiddenSize;
    public readonly int OutSize;
    private readonly double[] weights;

    public EvoBrainInference(int inSize, int hiddenSize, int outSize, string filePath)
    {
        InSize = inSize;
        HiddenSize = hiddenSize;
        OutSize = outSize;

        int expectedWeights = (inSize + 1) * hiddenSize
                            + (hiddenSize + 1) * hiddenSize
                            + (hiddenSize + 1) * outSize;

        string[] lines = File.ReadAllLines(filePath);
        // 1行目: generation, 2行目: best_score, 3行目: WEIGHTS
        int fileWeightsCount = int.Parse(lines[2].Trim());
        if (fileWeightsCount != expectedWeights)
        {
            throw new Exception($"重み数が一致しません: ファイル={fileWeightsCount}, 期待値={expectedWeights}");
        }

        // 4行目（インデックス3）から champion の重みを読み込む
        weights = new double[expectedWeights];
        for (int i = 0; i < expectedWeights; i++)
        {
            weights[i] = double.Parse(lines[3 + i].Trim());
        }
    }

    public double[] Think(double[] input)
    {
        if (input.Length != InSize)
            throw new ArgumentException($"入力サイズが一致しません: {input.Length} != {InSize}");

        double[] h1 = new double[HiddenSize];
        double[] h2 = new double[HiddenSize];
        double[] output = new double[OutSize];

        int wIdx = 0;

        // 1. 入力層 -> 中間層1（バイアス先頭 + 重み）
        for (int o = 0; o < HiddenSize; o++)
        {
            double sum = weights[wIdx++];
            for (int i = 0; i < InSize; i++)
                sum += input[i] * weights[wIdx++];
            h1[o] = Math.Tanh(sum);
        }

        // 2. 中間層1 -> 中間層2
        for (int o = 0; o < HiddenSize; o++)
        {
            double sum = weights[wIdx++];
            for (int i = 0; i < HiddenSize; i++)
                sum += h1[i] * weights[wIdx++];
            h2[o] = Math.Tanh(sum);
        }

        // 3. 中間層2 -> 出力層
        for (int o = 0; o < OutSize; o++)
        {
            double sum = weights[wIdx++];
            for (int i = 0; i < HiddenSize; i++)
                sum += h2[i] * weights[wIdx++];
            output[o] = Math.Tanh(sum);
        }

        return output;
    }
}
```

### 2. C++（Siv3D等）用 コピペ推論クラス (`EvoBrainInference.hpp`)

```cpp
#pragma once
#include <vector>
#include <string>
#include <fstream>
#include <cmath>
#include <stdexcept>

class EvoBrainInference {
public:
    int in_size, hidden_size, out_size;
    std::vector<double> weights;

    EvoBrainInference(int in_s, int hidden_s, int out_s, const std::string& filepath)
        : in_size(in_s), hidden_size(hidden_s), out_size(out_s) {
        int expected = (in_size + 1) * hidden_size
                     + (hidden_size + 1) * hidden_size
                     + (hidden_size + 1) * out_size;

        std::ifstream ifs(filepath);
        if (!ifs) throw std::runtime_error("ファイルを開けません: " + filepath);

        size_t generation = 0;
        double best_score = 0.0;
        int file_weights = 0;
        ifs >> generation >> best_score >> file_weights;

        if (file_weights != expected) {
            throw std::runtime_error("重み数が一致しません");
        }

        weights.resize(expected);
        for (int i = 0; i < expected; ++i) {
            ifs >> weights[i];
        }
    }

    std::vector<double> think(const std::vector<double>& input) const {
        std::vector<double> h1(hidden_size, 0.0);
        std::vector<double> h2(hidden_size, 0.0);
        std::vector<double> output(out_size, 0.0);

        int w_idx = 0;

        for (int o = 0; o < hidden_size; ++o) {
            double sum = weights[w_idx++];
            for (int i = 0; i < in_size; ++i) sum += input[i] * weights[w_idx++];
            h1[o] = std::tanh(sum);
        }
        for (int o = 0; o < hidden_size; ++o) {
            double sum = weights[w_idx++];
            for (int i = 0; i < hidden_size; ++i) sum += h1[i] * weights[w_idx++];
            h2[o] = std::tanh(sum);
        }
        for (int o = 0; o < out_size; ++o) {
            double sum = weights[w_idx++];
            for (int i = 0; i < hidden_size; ++i) sum += h2[i] * weights[w_idx++];
            output[o] = std::tanh(sum);
        }
        return output;
    }
};
```

### 3. その他の言語（Python / TypeScript / Godot等）へ移植したい場合（AI用プロンプト）

他の言語で推論器を作りたい場合は、以下を生成AIに貼り付けてください。

```text
以下のファイルフォーマット仕様と推論アルゴリズムに厳密に従い、[希望する言語名（例: Python / GDScript / TypeScript）] で `evo-brain` の学習済みモデルを読み込んで推論（Forward Pass）を行うクラスを実装してください。

# ファイルフォーマット仕様（1行1数値のテキスト形式）
- 1行目: `generation` (整数)
- 2行目: `best_score` (浮動小数点数)
- 3行目: `WEIGHTS` (整数。期待値 = `(IN + 1) * HIDDEN + (HIDDEN + 1) * HIDDEN + (HIDDEN + 1) * OUT` と一致検証すること)
- 4行目 〜 `3 + WEIGHTS` 行目: `champion` ネットワークのパラメータ配列（浮動小数点数）
- それ以降の `WEIGHTS` 行: `challenger` ネットワークのパラメータ配列（推論時は無視してよい）

# ネットワーク構造と演算順序（重要：バイアス先頭順）
層構成は `IN -> HIDDEN -> HIDDEN -> OUT` の全結合ネットワーク。活性化関数は全層（出力層含む）で `tanh` を使用。
パラメータ配列 `weights` のインデックス `w_idx = 0` から順に以下の順で読み出し計算を行うこと：
1. 入力層(`IN`) -> 中間層1(`HIDDEN`):
   各出力ニューロン `o` (`0..HIDDEN`) について、最初にバイアス `sum = weights[w_idx++]` を取り、続いて各入力 `i` (`0..IN`) について `sum += input[i] * weights[w_idx++]` を加算し、`h1[o] = tanh(sum)` とする。
2. 中間層1(`HIDDEN`) -> 中間層2(`HIDDEN`):
   同様に各 `o` (`0..HIDDEN`) についてバイアスを先頭に取り、`h1` との内積を計算して `h2[o] = tanh(sum)` とする。
3. 中間層2(`HIDDEN`) -> 出力層(`OUT`):
   同様に各 `o` (`0..OUT`) についてバイアスを先頭に取り、`h2` との内積を計算して `output[o] = tanh(sum)` とする。
```

---

## 🎓 就活生・学生の方へ（ポートフォリオ利用について）

本リポジトリのコードや学習済みモデルは、**就職活動やインターンシップ選考におけるポートフォリオ（作品制作・技術デモ）のベースとして自由にご活用いただけます！**

* **活用例**：
  * 学習済みモデル（`ai_memory_v5.txt`）を読み込んで動く2D/3Dゲームやビジュアライザの制作
  * 独自のタスク（迷路探索、レースAI、物理演算バランス制御など）用の `CurriculumStage` 実装
  * 遺伝的アルゴリズムの選択・突然変異ロジックの改良実験
## 🤖 生成AI（ChatGPT / Claude / Cursor等）を使った独自環境の自動生成

Rustの記述に慣れていない場合でも、以下のプロンプトをそのまま生成AIに貼り付け、`[ここに作りたいゲームの仕様を記述]` の部分だけを書き換えることで、コンパイル・実行エラーのない学習コードを即座に生成できます。

### コピペ用プロンプト

```text
あなたはRustおよび強化学習・神経進化（Neuroevolution）のエキスパートです。
提供された `evo-brain` クレートの厳密な仕様に従い、指定されたタスクを学習するための単一ファイルのRustコード（`examples/custom_game.rs` 想定）を生成してください。

# 1. `evo_brain` クレートの公開API・厳密な仕様（遵守必須）
- インポート:
  - `use evo_brain::{CurriculumStage, EvolutionTrainer, NeuralBrain};`
  - `use rand::Rng;`
- ニューラルネットワーク構造体:
  - `pub struct NeuralBrain<const IN: usize, const HIDDEN: usize, const OUT: usize, const WEIGHTS: usize>`
  - 構造: 入力層(`IN`) -> 中間層1(`HIDDEN`, `tanh`) -> 中間層2(`HIDDEN`, `tanh`) -> 出力層(`OUT`, `tanh`)
  - **重要（WEIGHTSの厳密な定数定義）**: `NeuralBrain` は内部で `assert_eq!(WEIGHTS, Self::EXPECTED_WEIGHTS)` を検証します。定義する型エイリアスの `WEIGHTS` は、必ず以下の式でコンパイル時定数として計算してください（1でもズレると実行時パニックになります）。
    `const WEIGHTS: usize = (IN + 1) * HIDDEN + (HIDDEN + 1) * HIDDEN + (HIDDEN + 1) * OUT;`
    （例: `IN=18, HIDDEN=24, OUT=5` の場合、`19*24 + 25*24 + 25*5 = 456 + 600 + 125 = 1181`）
  - 推論メソッド: `pub fn think(&mut self, input: &[f64; IN], record_activations: bool) -> [f64; OUT]`
    - 学習・評価時は `record_activations` に `false` を渡すこと。
    - `input` の全要素は `-1.0..=1.0` または `0.0..=1.0` の範囲に正規化すること。
    - 戻り値は各出力ノードに `tanh` を適用した `-1.0..=1.0` の固定長配列。
- カリキュラムトレイト:
  - `pub trait CurriculumStage<const IN: usize, const HIDDEN: usize, const OUT: usize, const WEIGHTS: usize>: Sync`
  - `fn name(&self) -> &str;`
  - `fn evaluate(&self, brain: &mut NeuralBrain<IN, HIDDEN, OUT, WEIGHTS>) -> f64;`
  - **並列実行制約（`Sync` 必須）**: `evaluate` は `rayon` の `par_iter_mut()` により複数スレッドから同時に呼ばれます。ステージ構造体（`self`）に可変状態や `Rc` / `RefCell` / 生ポインタ等の非 `Sync` 型を持たせず、シミュレーション状態はすべて `evaluate` メソッド内のローカル変数として生成・完結させること。
  - 乱数生成: `evaluate` 内で `let mut rng = rand::thread_rng();` を呼び出し、異なる初期条件で複数回（例: 5試行）シミュレーションした平均スコアを返すこと。
- 進化トレーナー構造体:
  - `pub struct EvolutionTrainer<const IN: usize, const HIDDEN: usize, const OUT: usize, const WEIGHTS: usize>`
  - `EvolutionTrainer::new(population_size: usize) -> Self` （※ `population_size` は必ず `4` 以上を指定すること。4未満はパニックします）
  - `trainer.step_generation(&stages);`
  - 公開フィールド: `trainer.generation: usize`, `trainer.best_score: f64`, `trainer.current_stage_idx: usize`, `trainer.champion: NeuralBrain<...>`
  - `trainer.next_stage(stages.len());`
  - `trainer.save_memory("custom_memory.txt").expect("保存失敗");`

# 2. コード品質・実装ルール
- 外部クレートは `evo_brain` と `rand` のみを使用し、ベクトル演算や物理演算はすべて標準ライブラリ（`std`）のみで自前実装すること。
- 評価ループ（`evaluate`）内でのヒープアロケーションを最小限に抑え、固定長配列や事前確保した `Vec` の再利用（`.clear()`）を徹底すること。
- 報酬設計（`evaluate` の戻り値）は、ゴール到達時のみのスパース報酬ではなく、「目標への接近度」「生存時間」「衝突・無駄行動へのペナルティ」を組み合わせた連続的なシェーピング報酬（Reward Shaping）を設計すること。
- 省略（`// ...` や `todo!()`）を一切含めず、`cargo run --example custom_game --release` でそのままコンパイル・実行可能な完全な単一ファイルコードを出力すること。

# 3. 今回作成したい学習タスクの仕様
[ここに作りたいゲームの仕様を記述してください]
（例：2Dのカーレースゲーム。コースの壁にぶつからないように周回し、前方5方向の距離センサーと現在速度を入力として、ハンドル操作とアクセル・ブレーキを出力する。ステージ1は直線コース、ステージ2はカーブを含むコースの2段階カリキュラムにしたい。）
```


※ポートフォリオとして提出・公開する際は、本リポジトリのURLを引用元（ベースライブラリ）として明記していただけると嬉しいです。

---

## 📄 ライセンス

[MIT License](LICENSE)
