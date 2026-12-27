-- Phase 2: Profile matching attributes, 1-on-1 sessions, reviews, and direct messaging
BEGIN;

-- 1. Enrich mentee_profiles with ML v2 matching columns
ALTER TABLE mentee_profiles
    ADD COLUMN IF NOT EXISTS current_skills VARCHAR[] DEFAULT '{}',
    ADD COLUMN IF NOT EXISTS industry VARCHAR(100),
    ADD COLUMN IF NOT EXISTS preferred_style VARCHAR(50);

-- 2. Enrich mentor_profiles with ML v2 matching columns
ALTER TABLE mentor_profiles
    ADD COLUMN IF NOT EXISTS skills VARCHAR[] DEFAULT '{}',
    ADD COLUMN IF NOT EXISTS industry VARCHAR(100),
    ADD COLUMN IF NOT EXISTS mentorship_style VARCHAR(50),
    ADD COLUMN IF NOT EXISTS availability_hours INTEGER DEFAULT 10;

-- 3. 1-on-1 Mentorship Sessions
CREATE TABLE IF NOT EXISTS mentorship_sessions (
    id               SERIAL PRIMARY KEY,
    request_id       INTEGER REFERENCES mentorship_requests(id) ON DELETE SET NULL,
    mentee_user_id   INTEGER NOT NULL REFERENCES users(id) ON DELETE CASCADE,
    mentor_id        INTEGER NOT NULL REFERENCES mentor_profiles(id) ON DELETE CASCADE,
    topic            VARCHAR(255) NOT NULL,
    notes            TEXT,
    scheduled_at     TIMESTAMPTZ NOT NULL,
    duration_minutes INTEGER NOT NULL DEFAULT 45,
    meeting_channel  VARCHAR(50) NOT NULL DEFAULT 'google_meet',
    meeting_link     VARCHAR(500),
    status           VARCHAR(20) NOT NULL DEFAULT 'requested',
    mentor_notes     TEXT,
    created_at       TIMESTAMPTZ DEFAULT NOW(),
    updated_at       TIMESTAMPTZ
);

CREATE INDEX IF NOT EXISTS idx_sessions_mentee ON mentorship_sessions(mentee_user_id);
CREATE INDEX IF NOT EXISTS idx_sessions_mentor ON mentorship_sessions(mentor_id);
CREATE INDEX IF NOT EXISTS idx_sessions_status ON mentorship_sessions(status);

-- 4. Post-Session Mentor Reviews
CREATE TABLE IF NOT EXISTS mentor_reviews (
    id             SERIAL PRIMARY KEY,
    session_id     INTEGER NOT NULL UNIQUE REFERENCES mentorship_sessions(id) ON DELETE CASCADE,
    mentor_id      INTEGER NOT NULL REFERENCES mentor_profiles(id) ON DELETE CASCADE,
    mentee_user_id INTEGER NOT NULL REFERENCES users(id) ON DELETE CASCADE,
    rating         INTEGER NOT NULL CHECK (rating BETWEEN 1 AND 5),
    feedback       TEXT,
    created_at     TIMESTAMPTZ DEFAULT NOW()
);

CREATE INDEX IF NOT EXISTS idx_reviews_mentor ON mentor_reviews(mentor_id);

-- 5. Direct Mentor-Mentee Messages (scoped to accepted mentorship connections)
CREATE TABLE IF NOT EXISTS direct_messages (
    id            SERIAL PRIMARY KEY,
    connection_id INTEGER NOT NULL REFERENCES mentorship_requests(id) ON DELETE CASCADE,
    sender_id     INTEGER NOT NULL REFERENCES users(id) ON DELETE CASCADE,
    recipient_id  INTEGER NOT NULL REFERENCES users(id) ON DELETE CASCADE,
    content       TEXT NOT NULL,
    is_read       BOOLEAN NOT NULL DEFAULT FALSE,
    created_at    TIMESTAMPTZ DEFAULT NOW()
);

CREATE INDEX IF NOT EXISTS idx_dm_connection ON direct_messages(connection_id);
CREATE INDEX IF NOT EXISTS idx_dm_recipient_unread ON direct_messages(recipient_id, is_read);

COMMIT;
