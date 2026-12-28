-- Phase 3: Assignment submissions & grading + interactive quiz attempts
BEGIN;

CREATE TABLE IF NOT EXISTS assignment_submissions (
    id              SERIAL PRIMARY KEY,
    assignment_id   INTEGER NOT NULL REFERENCES assignments(id) ON DELETE CASCADE,
    user_id         INTEGER NOT NULL REFERENCES users(id) ON DELETE CASCADE,
    submission_text TEXT,
    submission_url  VARCHAR(500),
    status          VARCHAR(20) NOT NULL DEFAULT 'submitted',
    score           INTEGER,
    feedback        TEXT,
    graded_by       INTEGER REFERENCES users(id) ON DELETE SET NULL,
    submitted_at    TIMESTAMPTZ DEFAULT NOW(),
    graded_at       TIMESTAMPTZ,
    CONSTRAINT uq_assignment_user_submission UNIQUE (assignment_id, user_id)
);

CREATE INDEX IF NOT EXISTS idx_assign_sub_assignment ON assignment_submissions(assignment_id);
CREATE INDEX IF NOT EXISTS idx_assign_sub_user ON assignment_submissions(user_id);

CREATE TABLE IF NOT EXISTS quiz_attempts (
    id              SERIAL PRIMARY KEY,
    quiz_id         INTEGER NOT NULL REFERENCES quizzes(id) ON DELETE CASCADE,
    user_id         INTEGER NOT NULL REFERENCES users(id) ON DELETE CASCADE,
    answers         JSONB NOT NULL DEFAULT '[]'::jsonb,
    score           INTEGER NOT NULL DEFAULT 0,
    correct_count   INTEGER NOT NULL DEFAULT 0,
    total_questions INTEGER NOT NULL DEFAULT 0,
    passed          BOOLEAN NOT NULL DEFAULT FALSE,
    submitted_at    TIMESTAMPTZ DEFAULT NOW()
);

CREATE INDEX IF NOT EXISTS idx_quiz_attempts_quiz ON quiz_attempts(quiz_id);
CREATE INDEX IF NOT EXISTS idx_quiz_attempts_user ON quiz_attempts(user_id);

COMMIT;
