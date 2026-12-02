use evo_brain::{CurriculumStage, EvolutionTrainer, NeuralBrain};
use rand::Rng;

const FIELD_WIDTH: f64 = 800.0;
const FIELD_HEIGHT: f64 = 600.0;
const MARGIN: f64 = 30.0;
const TRIALS_PER_GEN: usize = 5;

// 層構成: 18 -> 24 -> 24 -> 5 (重み総数 = 1181)
type MyBrain = NeuralBrain<18, 24, 5, 1181>;

#[derive(Clone, Copy, Default)]
struct Vec2 {
    x: f64,
    y: f64,
}

impl Vec2 {
    fn new(x: f64, y: f64) -> Self {
        Self { x, y }
    }
    fn length(self) -> f64 {
        (self.x * self.x + self.y * self.y).sqrt()
    }
    fn distance_to(self, other: Vec2) -> f64 {
        Vec2::new(self.x - other.x, self.y - other.y).length()
    }
    fn limit_length(self, max_len: f64) -> Self {
        let len = self.length();
        if len > max_len && len > 0.0 {
            Self::new(self.x * max_len / len, self.y * max_len / len)
        } else {
            self
        }
    }
    fn normalized_or(self, fallback: Vec2) -> Self {
        let len = self.length();
        if len > 1e-6 {
            Self::new(self.x / len, self.y / len)
        } else {
            fallback
        }
    }
    fn dot(self, other: Vec2) -> f64 {
        self.x * other.x + self.y * other.y
    }
}

struct Bullet {
    pos: Vec2,
    vel: Vec2,
    radius: f64,
    is_dead: bool,
}

struct Agent {
    pos: Vec2,
    vel: Vec2,
    hp: i32,
    shot_timer: f64,
}

impl Agent {
    fn new(pos: Vec2) -> Self {
        Self {
            pos,
            vel: Vec2::default(),
            hp: 3,
            shot_timer: 0.0,
        }
    }

    fn observe(&self, bullets: &[Bullet], target_pos: Vec2, target_vel: Vec2) -> [f64; 18] {
        let sense_range = 300.0;
        let max_speed = 260.0;
        let shot_interval = 0.25;

        let danger_left = (1.0 - (self.pos.x - MARGIN) / sense_range)
            .clamp(0.0, 1.0)
            .powi(2);
        let danger_right = (1.0 - ((FIELD_WIDTH - MARGIN) - self.pos.x) / sense_range)
            .clamp(0.0, 1.0)
            .powi(2);
        let danger_top = (1.0 - (self.pos.y - MARGIN) / sense_range)
            .clamp(0.0, 1.0)
            .powi(2);
        let danger_bottom = (1.0 - ((FIELD_HEIGHT - MARGIN) - self.pos.y) / sense_range)
            .clamp(0.0, 1.0)
            .powi(2);

        let mut min_dist = f64::INFINITY;
        let mut rel_bullet_pos = Vec2::default();
        let mut rel_bullet_vel = Vec2::default();
        for b in bullets {
            if b.is_dead {
                continue;
            }
            let d = self.pos.distance_to(b.pos);
            if d < min_dist {
                min_dist = d;
                rel_bullet_pos = Vec2::new((b.pos.x - self.pos.x) / 800.0, (b.pos.y - self.pos.y) / 800.0);
                rel_bullet_vel = Vec2::new(b.vel.x / 350.0, b.vel.y / 350.0);
            }
        }

        let dist = self.pos.distance_to(target_pos);
        let rel = Vec2::new(target_pos.x - self.pos.x, target_pos.y - self.pos.y);
        let rel_vel = Vec2::new(target_vel.x - self.vel.x, target_vel.y - self.vel.y);

        [
            danger_left,
            danger_right,
            danger_top,
            danger_bottom,
            self.vel.x / max_speed,
            self.vel.y / max_speed,
            ((target_pos.x - self.pos.x) / 400.0).clamp(-1.0, 1.0),
            ((target_pos.y - self.pos.y) / 300.0).clamp(-1.0, 1.0),
            target_vel.x / max_speed,
            target_vel.y / max_speed,
            rel_bullet_pos.x,
            rel_bullet_pos.y,
            rel_bullet_vel.x,
            rel_bullet_vel.y,
            (1.0 - (self.shot_timer / shot_interval)).clamp(0.0, 1.0),
            (dist / 800.0).clamp(0.0, 1.0),
            (dist / 350.0).clamp(0.0, 2.0),
            (rel.normalized_or(Vec2::default()).dot(rel_vel) / 300.0).clamp(-1.0, 1.0),
        ]
    }

    fn update(
        &mut self,
        brain: &mut MyBrain,
        all_bullets: &[Bullet],
        new_bullets: &mut Vec<Bullet>,
        target_pos: Vec2,
        target_vel: Vec2,
        can_shoot: bool,
        dt: f64,
    ) {
        if self.shot_timer > 0.0 {
            self.shot_timer -= dt;
        }

        let obs = self.observe(all_bullets, target_pos, target_vel);
        let [move_x, move_y, aim_x, aim_y, shoot_val] = brain.think(&obs, false);
        let thrust = Vec2::new(move_x, move_y).limit_length(1.0);
        let accel = 3500.0;
        let max_speed = 260.0;
        let damping = 0.82_f64.powf(dt * 60.0);

        self.vel.x = (self.vel.x + thrust.x * accel * dt) * damping;
        self.vel.y = (self.vel.y + thrust.y * accel * dt) * damping;
        self.vel = self.vel.limit_length(max_speed);

        self.pos.x += self.vel.x * dt;
        self.pos.y += self.vel.y * dt;

        if self.pos.x <= MARGIN
            || self.pos.x >= FIELD_WIDTH - MARGIN
            || self.pos.y <= MARGIN
            || self.pos.y >= FIELD_HEIGHT - MARGIN
        {
            self.hp = 0;
            return;
        }

        if can_shoot && shoot_val > 0.0 && self.shot_timer <= 0.0 {
            self.shot_timer = 0.25;
            let aim = Vec2::new(aim_x, aim_y).normalized_or(Vec2::new(0.0, -1.0));
            new_bullets.push(Bullet {
                pos: self.pos,
                vel: Vec2::new(aim.x * 350.0, aim.y * 350.0),
                radius: 6.0,
                is_dead: false,
            });
        }
    }
}
struct TestCourse {
    start_pos: Vec2,
    target_pos: Vec2,
    target_vel: Vec2,
}

fn generate_courses(moving_target: bool) -> Vec<TestCourse> {
    let mut rng = rand::thread_rng();
    let mut courses = Vec::with_capacity(TRIALS_PER_GEN);
    for _ in 0..TRIALS_PER_GEN {
        let start_pos = Vec2::new(rng.gen_range(120.0..=680.0), rng.gen_range(120.0..=480.0));
        let mut target_pos;
        loop {
            target_pos = Vec2::new(rng.gen_range(100.0..=700.0), rng.gen_range(100.0..=500.0));
            if target_pos.distance_to(start_pos) >= 200.0 {
                break;
            }
        }
        let target_vel = if moving_target {
            let angle = rng.gen_range(0.0..std::f64::consts::TAU);
            let speed = rng.gen_range(100.0..=180.0);
            Vec2::new(angle.cos() * speed, angle.sin() * speed)
        } else {
            Vec2::default()
        };
        courses.push(TestCourse {
            start_pos,
            target_pos,
            target_vel,
        });
    }
    courses
}

/// ステージ定義（訓練1：移動 / 訓練2：固定射撃 / 訓練3：偏差射撃）
enum ShooterStage {
    MoveRace,
    StaticShoot,
    MovingShoot,
}

impl CurriculumStage<18, 24, 5, 1181> for ShooterStage {
    fn name(&self) -> &str {
        match self {
            ShooterStage::MoveRace => "訓練1: クイック移動テスト",
            ShooterStage::StaticShoot => "訓練2: 固定の的への射撃",
            ShooterStage::MovingShoot => "訓練3: 動く的への偏差射撃",
        }
    }

    fn evaluate(&self, brain: &mut MyBrain) -> f64 {
        match self {
            ShooterStage::MoveRace => {
                let courses = generate_courses(false);
                let dt = 1.0 / 30.0;
                let max_time = 5.0;
                let goal_radius = 25.0;
                let mut total_score = 0.0;
                let empty_bullets = Vec::new();
                let mut dummy_new = Vec::new();

                for c in &courses {
                    let mut agent = Agent::new(c.start_pos);
                    let start_dist = c.start_pos.distance_to(c.target_pos);
                    let mut min_dist = start_dist;
                    let mut elapsed = 0.0;
                    let mut reached = false;
                    let mut crashed = false;

                    while elapsed < max_time {
                        elapsed += dt;
                        agent.update(brain, &empty_bullets, &mut dummy_new, c.target_pos, Vec2::default(), false, dt);
                        if agent.hp <= 0 {
                            crashed = true;
                            break;
                        }
                        let d = agent.pos.distance_to(c.target_pos);
                        if d < min_dist {
                            min_dist = d;
                        }
                        if d <= goal_radius + 12.0 {
                            reached = true;
                            break;
                        }
                    }

                    let progress = (start_dist - min_dist) * 1.5;
                    if crashed {
                        total_score += -500.0 + (elapsed * 30.0) + (progress * 0.2);
                    } else if reached {
                        total_score += 800.0 + (max_time - elapsed) * 300.0;
                    } else {
                        total_score += progress;
                    }
                }
                total_score / courses.len() as f64
            }
            ShooterStage::StaticShoot | ShooterStage::MovingShoot => {
                let moving = matches!(self, ShooterStage::MovingShoot);
                let courses = generate_courses(moving);
                let dt = 1.0 / 30.0;
                let max_time = 8.0;
                let min_safe_dist = 140.0;
                let mut total_score = 0.0;

                for c in &courses {
                    let mut bullets: Vec<Bullet> = Vec::new();
                    let mut new_bullets: Vec<Bullet> = Vec::new();
                    let mut agent = Agent::new(c.start_pos);
                    let mut t_pos = c.target_pos;
                    let mut t_vel = c.target_vel;
                    let t_radius = 24.0;
                    let mut t_hp = 5;

                    let mut elapsed = 0.0;
                    let mut survival = 0.0;
                    let mut hits = 0;
                    let mut misses = 0;
                    let mut close_penalty = 0.0;
                    let mut move_penalty = 0.0;
                    let mut near_bonus = 0.0;
                    let mut crashed = false;

                    while elapsed < max_time && t_hp > 0 {
                        elapsed += dt;
                        survival += dt;
                        move_penalty += agent.vel.length() * 0.001;

                        t_pos.x += t_vel.x * dt;
                        t_pos.y += t_vel.y * dt;
                        if t_pos.x < MARGIN + t_radius { t_pos.x = MARGIN + t_radius; t_vel.x *= -1.0; }
                        if t_pos.x > FIELD_WIDTH - MARGIN - t_radius { t_pos.x = FIELD_WIDTH - MARGIN - t_radius; t_vel.x *= -1.0; }
                        if t_pos.y < MARGIN + t_radius { t_pos.y = MARGIN + t_radius; t_vel.y *= -1.0; }
                        if t_pos.y > FIELD_HEIGHT - MARGIN - t_radius { t_pos.y = FIELD_HEIGHT - MARGIN - t_radius; t_vel.y *= -1.0; }

                        new_bullets.clear();
                        agent.update(brain, &bullets, &mut new_bullets, t_pos, t_vel, true, dt);
                        bullets.append(&mut new_bullets);

                        if agent.hp <= 0 {
                            crashed = true;
                            break;
                        }

                        let dist = agent.pos.distance_to(t_pos);
                        if dist < min_safe_dist {
                            close_penalty += (min_safe_dist - dist) * 0.05;
                        }

                        for b in &mut bullets {
                            b.pos.x += b.vel.x * dt;
                            b.pos.y += b.vel.y * dt;
                            if b.pos.distance_to(t_pos) <= b.radius + t_radius {
                                t_hp -= 1;
                                hits += 1;
                                b.is_dead = true;
                            } else if b.pos.x < 0.0 || b.pos.x > FIELD_WIDTH || b.pos.y < 0.0 || b.pos.y > FIELD_HEIGHT {
                                misses += 1;
                                let d = b.pos.distance_to(t_pos);
                                near_bonus += (200.0 - d).max(0.0) * 0.05;
                                b.is_dead = true;
                            }
                        }
                        bullets.retain(|b| !b.is_dead);
                    }

                    if crashed {
                        total_score += -500.0 + (hits as f64 * 150.0) - move_penalty;
                    } else {
                        let clear_bonus = if t_hp <= 0 { 500.0 + (max_time - elapsed) * 150.0 } else { 0.0 };
                        total_score += (hits as f64 * 300.0) + clear_bonus - (misses as f64 * 8.0) - close_penalty + near_bonus;
                    }
                    total_score += survival * 20.0;
                }
                total_score / courses.len() as f64
            }
        }
    }
}

fn main() {
    let stages = vec![
        ShooterStage::MoveRace,
        ShooterStage::StaticShoot,
        ShooterStage::MovingShoot,
    ];

    let mut trainer = EvolutionTrainer::<18, 24, 5, 1181>::new(32);

    println!("=== カリキュラム並列学習スタート（全CPUコア稼働） ===");
    for _ in 0..300 {
        trainer.step_generation(&stages);

        if trainer.generation % 25 == 0 {
            println!(
                "第{:4}世代 | {} | 最高スコア: {:.1}",
                trainer.generation,
                stages[trainer.current_stage_idx].name(),
                trainer.best_score
            );
        }

        // 例: 100世代ごとに次の訓練ステージへカリキュラム切り替え
        if trainer.generation % 100 == 0 && trainer.current_stage_idx + 1 < stages.len() {
            trainer.next_stage(stages.len());
            println!(
                ">>> カリキュラム切替！次は「{}」へ進みます <<<",
                stages[trainer.current_stage_idx].name()
            );
        }
    }

    trainer
        .save_memory("ai_memory_v5.txt")
        .expect("セーブに失敗しました");
    println!("完了！ai_memory_v5.txt に保存しました（Siv3D版でそのままロード可能です）");
}
