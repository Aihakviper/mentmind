-- Phase 5: In-App Notifications, Paystack v2 Mentor Payouts, Paid 1-on-1 Sessions & Course Certificates
-- Safe to run multiple times (idempotent).

CREATE TABLE IF NOT EXISTS notifications (
    id SERIAL PRIMARY KEY,
    user_id INTEGER NOT NULL REFERENCES users(id) ON DELETE CASCADE,
    type VARCHAR(40) NOT NULL DEFAULT 'general',
    title VARCHAR(255) NOT NULL,
    message TEXT NOT NULL,
    link VARCHAR(500),
    is_read BOOLEAN NOT NULL DEFAULT FALSE,
    created_at TIMESTAMPTZ DEFAULT NOW()
);
CREATE INDEX IF NOT EXISTS ix_notifications_user_read ON notifications (user_id, is_read);

ALTER TABLE mentor_profiles
    ADD COLUMN IF NOT EXISTS session_fee_ngn INTEGER NOT NULL DEFAULT 0;

ALTER TABLE mentorship_sessions
    ADD COLUMN IF NOT EXISTS fee_ngn INTEGER NOT NULL DEFAULT 0,
    ADD COLUMN IF NOT EXISTS payment_status VARCHAR(20) NOT NULL DEFAULT 'free';

CREATE TABLE IF NOT EXISTS mentor_payout_accounts (
    id SERIAL PRIMARY KEY,
    user_id INTEGER NOT NULL UNIQUE REFERENCES users(id) ON DELETE CASCADE,
    bank_name VARCHAR(120) NOT NULL,
    account_number VARCHAR(30) NOT NULL,
    account_name VARCHAR(255) NOT NULL,
    updated_at TIMESTAMPTZ DEFAULT NOW()
);

CREATE TABLE IF NOT EXISTS payout_requests (
    id SERIAL PRIMARY KEY,
    mentor_user_id INTEGER NOT NULL REFERENCES users(id) ON DELETE CASCADE,
    amount_ngn INTEGER NOT NULL,
    bank_name VARCHAR(120) NOT NULL,
    account_number VARCHAR(30) NOT NULL,
    account_name VARCHAR(255) NOT NULL,
    status VARCHAR(20) NOT NULL DEFAULT 'pending',
    admin_note TEXT,
    reference VARCHAR(120),
    processed_by INTEGER REFERENCES users(id),
    processed_at TIMESTAMPTZ,
    created_at TIMESTAMPTZ DEFAULT NOW()
);
CREATE INDEX IF NOT EXISTS ix_payout_requests_mentor ON payout_requests (mentor_user_id, status);

CREATE TABLE IF NOT EXISTS course_certificates (
    id SERIAL PRIMARY KEY,
    user_id INTEGER NOT NULL REFERENCES users(id) ON DELETE CASCADE,
    course_id INTEGER NOT NULL REFERENCES courses(id) ON DELETE CASCADE,
    certificate_code VARCHAR(40) NOT NULL UNIQUE,
    student_name VARCHAR(255) NOT NULL,
    course_title VARCHAR(255) NOT NULL,
    instructor_name VARCHAR(255),
    issued_at TIMESTAMPTZ DEFAULT NOW(),
    CONSTRAINT uq_user_course_certificate UNIQUE (user_id, course_id)
);
CREATE INDEX IF NOT EXISTS ix_course_certificates_code ON course_certificates (certificate_code);
