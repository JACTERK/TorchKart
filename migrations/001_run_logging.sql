CREATE TABLE runs (
    id UUID PRIMARY KEY,
    mode TEXT NOT NULL CHECK (mode IN ('training', 'evaluation')),
    config JSONB NOT NULL,
    seed BIGINT NOT NULL,
    architecture TEXT NOT NULL,
    started_at TIMESTAMPTZ NOT NULL,
    ended_at TIMESTAMPTZ,
    last_seen_at TIMESTAMPTZ NOT NULL,
    status TEXT NOT NULL CHECK (status IN ('running', 'completed', 'interrupted', 'failed')),
    initial_global_step BIGINT NOT NULL,
    global_step BIGINT NOT NULL,
    initial_update BIGINT NOT NULL,
    update_number BIGINT NOT NULL,
    run_dir TEXT NOT NULL,
    source_run_id UUID REFERENCES runs(id),
    checkpoint JSONB NOT NULL,
    metadata JSONB NOT NULL,
    lost_races BIGINT NOT NULL DEFAULT 0,
    lost_updates BIGINT NOT NULL DEFAULT 0
);

CREATE TABLE races (
    id UUID PRIMARY KEY,
    run_id UUID NOT NULL REFERENCES runs(id),
    environment_index INTEGER NOT NULL CHECK (environment_index >= 0),
    attempt_number BIGINT NOT NULL CHECK (attempt_number > 0),
    outcome TEXT NOT NULL CHECK (outcome IN (
        'completed', 'stuck', 'emulator_error', 'recovery_reset',
        'interrupted', 'run_end', 'error'
    )),
    started_at TIMESTAMPTZ NOT NULL,
    ended_at TIMESTAMPTZ NOT NULL,
    wall_duration_seconds DOUBLE PRECISION NOT NULL CHECK (wall_duration_seconds >= 0),
    global_step BIGINT NOT NULL,
    update_number BIGINT,
    reward DOUBLE PRECISION,
    episode_steps BIGINT NOT NULL CHECK (episode_steps >= 0),
    final_lap INTEGER,
    estimated_race_time_seconds DOUBLE PRECISION,
    avg_speed DOUBLE PRECISION,
    wall_hits INTEGER NOT NULL,
    avg_progress_per_step DOUBLE PRECISION,
    drift_boosts INTEGER NOT NULL,
    mushrooms_used INTEGER NOT NULL,
    mushrooms_wasted INTEGER NOT NULL,
    UNIQUE (run_id, environment_index, attempt_number),
    CHECK ((outcome = 'completed') = (estimated_race_time_seconds IS NOT NULL))
);
CREATE INDEX races_run_outcome_step ON races (run_id, outcome, global_step);

CREATE TABLE training_updates (
    run_id UUID NOT NULL REFERENCES runs(id),
    update_number BIGINT NOT NULL,
    global_step BIGINT NOT NULL,
    recorded_at TIMESTAMPTZ NOT NULL,
    elapsed_seconds DOUBLE PRECISION NOT NULL,
    steps_per_second DOUBLE PRECISION NOT NULL,
    learning_rate DOUBLE PRECISION,
    policy_loss DOUBLE PRECISION,
    value_loss DOUBLE PRECISION,
    entropy DOUBLE PRECISION,
    approx_kl DOUBLE PRECISION,
    clip_fraction DOUBLE PRECISION,
    grad_norm DOUBLE PRECISION,
    explained_variance DOUBLE PRECISION,
    head_entropies JSONB NOT NULL,
    checkpoint_path TEXT,
    PRIMARY KEY (run_id, update_number)
);
