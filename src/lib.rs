use rand::Rng;
use rayon::prelude::*;
use std::fs::File;
use std::io::{BufRead, BufReader, BufWriter, Write};
use std::path::Path;

/// 訓練ステージ（カリキュラム）を定義するためのトレイト
pub trait CurriculumStage<
    const IN: usize,
    const HIDDEN: usize,
    const OUT: usize,
    const WEIGHTS: usize,
>: Sync
{
    fn name(&self) -> &str;
    fn evaluate(&self, brain: &mut NeuralBrain<IN, HIDDEN, OUT, WEIGHTS>) -> f64;
}


#[derive(Clone, Debug)]
pub struct Activations<const IN: usize, const HIDDEN: usize, const OUT: usize> {
    pub input: [f64; IN],
    pub hidden1: [f64; HIDDEN],
    pub hidden2: [f64; HIDDEN],
    pub output: [f64; OUT],
}

impl<const IN: usize, const HIDDEN: usize, const OUT: usize> Default
    for Activations<IN, HIDDEN, OUT>
{
    fn default() -> Self {
        Self {
            input: [0.0; IN],
            hidden1: [0.0; HIDDEN],
            hidden2: [0.0; HIDDEN],
            output: [0.0; OUT],
        }
    }
}

/// 固定長配列を再利用する4層ニューラルネットワーク（入力 -> 中間1 -> 中間2 -> 出力）
#[derive(Clone, Debug)]
pub struct NeuralBrain<
    const IN: usize,
    const HIDDEN: usize,
    const OUT: usize,
    const WEIGHTS: usize,
> {
    pub weights: [f64; WEIGHTS],
    pub last_activations: Activations<IN, HIDDEN, OUT>,
}



impl<const IN: usize, const HIDDEN: usize, const OUT: usize, const WEIGHTS: usize> Default
    for NeuralBrain<IN, HIDDEN, OUT, WEIGHTS>
{
    fn default() -> Self {
        Self::new()
    }
}

impl<const IN: usize, const HIDDEN: usize, const OUT: usize, const WEIGHTS: usize>
    NeuralBrain<IN, HIDDEN, OUT, WEIGHTS>
{
    pub const EXPECTED_WEIGHTS: usize =
        (IN + 1) * HIDDEN + (HIDDEN + 1) * HIDDEN + (HIDDEN + 1) * OUT;

    pub fn new() -> Self {
        assert_eq!(
            WEIGHTS,
            Self::EXPECTED_WEIGHTS,
            "WEIGHTSの値が層構成と一致しません。期待値: {}",
            Self::EXPECTED_WEIGHTS
        );

        let mut rng = rand::thread_rng();
        let mut weights = [0.0; WEIGHTS];
        for w in &mut weights {
            *w = rng.gen_range(-0.8..=0.8);
        }

        Self {
    weights,
    last_activations: Activations::default(),
}

    }

    pub fn mutate(&self, rate: f64, strength: f64) -> Self {
        let mut rng = rand::thread_rng();
        let mut next = self.clone();

        for w in &mut next.weights {
            if rng.gen_bool(rate) {
                *w += rng.gen_range(-strength..=strength);
                *w = w.clamp(-5.0, 5.0);
            } else if rng.gen_bool(0.015) {
                *w = rng.gen_range(-2.0..=2.0);
            }
        }
        next
    }

    pub fn think(&mut self, input: &[f64; IN], record_activations: bool) -> [f64; OUT] {
        let mut h1 = [0.0; HIDDEN];
        let mut h2 = [0.0; HIDDEN];
        let mut output = [0.0; OUT];

        if record_activations {
            self.last_activations.input = *input;
}
        let mut w_idx = 0;

        // 1. 入力層 -> 中間層1
        for o in 0..HIDDEN {
            let mut sum = self.weights[w_idx];
            w_idx += 1;
            for i in 0..IN {
                sum += input[i] * self.weights[w_idx];
                w_idx += 1;
            }
            let val = sum.tanh();
            h1[o] = val;
            if record_activations {
                self.last_activations.hidden1[o] = val;
            }
        }

        // 2. 中間層1 -> 中間層2
        for o in 0..HIDDEN {
            let mut sum = self.weights[w_idx];
            w_idx += 1;
            for i in 0..HIDDEN {
                sum += h1[i] * self.weights[w_idx];
                w_idx += 1;
            }
            let val = sum.tanh();
            h2[o] = val;
            if record_activations {
                self.last_activations.hidden2[o] = val;
            }
        }

        // 3. 中間層2 -> 出力層
        for o in 0..OUT {
            let mut sum = self.weights[w_idx];
            w_idx += 1;
            for i in 0..HIDDEN {
                sum += h2[i] * self.weights[w_idx];
                w_idx += 1;
            }
            let val = sum.tanh();
            output[o] = val;
            if record_activations {
                self.last_activations.output[o] = val;
            }
        }

        output
    }
}
/// 遺伝的アルゴリズム＋カリキュラム切り替えを管理する進化エンジン
pub struct EvolutionTrainer<
    const IN: usize,
    const HIDDEN: usize,
    const OUT: usize,
    const WEIGHTS: usize,
> {
    pub generation: usize,
    pub best_score: f64,
    pub population_size: usize,
    pub champion: NeuralBrain<IN, HIDDEN, OUT, WEIGHTS>,
    pub challenger: NeuralBrain<IN, HIDDEN, OUT, WEIGHTS>,
    pub current_stage_idx: usize,
}

impl<const IN: usize, const HIDDEN: usize, const OUT: usize, const WEIGHTS: usize>
    EvolutionTrainer<IN, HIDDEN, OUT, WEIGHTS>
{
    pub fn new(population_size: usize) -> Self {
        assert!(population_size >= 4, "population_sizeは4以上を指定してください");
        let champion = NeuralBrain::new();
        let challenger = champion.mutate(0.12, 0.35);

        Self {
            generation: 1,
            best_score: -9999.0,
            population_size,
            champion,
            challenger,
            current_stage_idx: 0,
        }
    }

    pub fn reset(&mut self) {
        self.champion = NeuralBrain::new();
        self.challenger = self.champion.mutate(0.12, 0.35);
        self.best_score = -9999.0;
        self.generation = 1;
    }

    pub fn set_stage(&mut self, stage_idx: usize, total_stages: usize) {
        if total_stages == 0 {
            return;
        }
        self.current_stage_idx = stage_idx % total_stages;
        self.best_score = -9999.0;
    }

    pub fn next_stage(&mut self, total_stages: usize) {
        self.set_stage(self.current_stage_idx + 1, total_stages);
    }

    pub fn step_generation<S>(&mut self, stages: &[S])
    where
        S: CurriculumStage<IN, HIDDEN, OUT, WEIGHTS>,
    {
        if stages.is_empty() {
            return;
        }
        let stage = &stages[self.current_stage_idx % stages.len()];
        self.generation += 1;

        let mut population = Vec::with_capacity(self.population_size);
        population.push(self.champion.clone());
        population.push(self.champion.clone());

        let half = self.population_size / 2;
        for i in 2..self.population_size {
            if i < half {
                population.push(self.champion.mutate(0.10, 0.25));
            } else {
                population.push(self.champion.mutate(0.25, 0.55));
            }
        }

        let scores: Vec<f64> = population
            .par_iter_mut()
            .map(|brain| stage.evaluate(brain))
            .collect();

        let mut best_idx = 0;
        let mut top_score = f64::NEG_INFINITY;
        for (i, &score) in scores.iter().enumerate() {
            if score > top_score {
                top_score = score;
                best_idx = i;
            }
        }

        self.best_score = top_score;
        self.champion = population[best_idx].clone();
        self.challenger = self.champion.mutate(0.12, 0.35);
    }

    pub fn save_memory<P: AsRef<Path>>(&self, path: P) -> std::io::Result<()> {
        let file = File::create(path)?;
        let mut writer = BufWriter::new(file);

        writeln!(writer, "{}", self.generation)?;
        writeln!(writer, "{}", self.best_score)?;
        writeln!(writer, "{}", WEIGHTS)?;

        for &w in &self.champion.weights {
            writeln!(writer, "{}", w)?;
        }
        for &w in &self.challenger.weights {
            writeln!(writer, "{}", w)?;
        }
        writer.flush()?;
        Ok(())
    }

    pub fn load_memory<P: AsRef<Path>>(&mut self, path: P) -> std::io::Result<()> {
        let file = File::open(path)?;
        let mut lines = BufReader::new(file).lines();

        let parse_f64 = |opt: Option<std::io::Result<String>>| -> std::io::Result<f64> {
            let line = opt.ok_or_else(|| {
                std::io::Error::new(std::io::ErrorKind::InvalidData, "データ不足")
            })??;
            line.trim()
                .parse()
                .map_err(|e| std::io::Error::new(std::io::ErrorKind::InvalidData, e))
        };

        let generation = parse_f64(lines.next())? as usize;
        let best_score = parse_f64(lines.next())?;
        let weight_count = parse_f64(lines.next())? as usize;

        if weight_count != WEIGHTS {
            return Err(std::io::Error::new(
                std::io::ErrorKind::InvalidData,
                format!("重み数不一致: {} != {}", weight_count, WEIGHTS),
            ));
        }

        let mut champ_weights = [0.0; WEIGHTS];
        for w in &mut champ_weights {
            *w = parse_f64(lines.next())?;
        }

        let mut chal_weights = [0.0; WEIGHTS];
        for w in &mut chal_weights {
            *w = parse_f64(lines.next())?;
        }

        self.generation = generation;
        self.best_score = best_score;
        self.champion.weights = champ_weights;
        self.challenger.weights = chal_weights;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    struct DummyStage;
    impl CurriculumStage<18, 24, 5, 1181> for DummyStage {
        fn name(&self) -> &str {
            "テストステージ"
        }
        fn evaluate(&self, brain: &mut NeuralBrain<18, 24, 5, 1181>) -> f64 {
            let out = brain.think(&[0.5; 18], false);
            out.iter().sum()
        }
    }

    #[test]
    fn test_evolution_and_curriculum() {
        let mut trainer = EvolutionTrainer::<18, 24, 5, 1181>::new(32);
        let stages = vec![DummyStage, DummyStage];

        trainer.step_generation(&stages);
        assert_eq!(trainer.generation, 2);

        trainer.next_stage(stages.len());
        assert_eq!(trainer.current_stage_idx, 1);
        assert_eq!(trainer.best_score, -9999.0);
    }
}
