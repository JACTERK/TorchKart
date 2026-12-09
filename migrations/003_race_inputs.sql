-- Inputs of each logged race with at least one step, replayed by replay_race.py.
CREATE TABLE race_inputs (
    race_id UUID PRIMARY KEY REFERENCES races(id) ON DELETE CASCADE,
    frame_skip SMALLINT NOT NULL CHECK (frame_skip BETWEEN 0 AND 255),
    -- zlib stream of the 4 action bytes (throttle, steering, drift, item) of each
    -- answered 'S' command, in order: exactly races.episode_steps steps.
    actions BYTEA NOT NULL,
    -- 50-byte state returned for the last step; a faithful replay reproduces it.
    final_state BYTEA NOT NULL
);
-- actions is already compressed: store long values out of line without recompressing.
ALTER TABLE race_inputs ALTER COLUMN actions SET STORAGE EXTERNAL;
