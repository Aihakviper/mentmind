-- Quiz attempt limits, mentor-controlled answer release, and per-mentee reopen grants
ALTER TABLE quizzes
    ADD COLUMN IF NOT EXISTS max_attempts INTEGER NOT NULL DEFAULT 1,
    ADD COLUMN IF NOT EXISTS show_answers BOOLEAN NOT NULL DEFAULT FALSE,
    ADD COLUMN IF NOT EXISTS extra_attempts_by_user JSON NOT NULL DEFAULT '{}'::json;
