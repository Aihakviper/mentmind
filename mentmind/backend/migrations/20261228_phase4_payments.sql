-- Phase 4: Paystack NGN Payments & Mentor Earnings table
CREATE TABLE IF NOT EXISTS payments (
    id SERIAL PRIMARY KEY,
    user_id INTEGER NOT NULL REFERENCES users(id),
    mentor_user_id INTEGER REFERENCES users(id),
    item_type VARCHAR(30) NOT NULL DEFAULT 'course',
    item_id INTEGER NOT NULL,
    item_title VARCHAR(255),
    amount_ngn INTEGER NOT NULL,
    platform_fee_ngn INTEGER NOT NULL DEFAULT 0,
    mentor_payout_ngn INTEGER NOT NULL DEFAULT 0,
    currency VARCHAR(10) NOT NULL DEFAULT 'NGN',
    provider VARCHAR(30) NOT NULL DEFAULT 'paystack',
    reference VARCHAR(100) NOT NULL UNIQUE,
    status VARCHAR(20) NOT NULL DEFAULT 'pending',
    authorization_url VARCHAR(500),
    paid_at TIMESTAMPTZ,
    created_at TIMESTAMPTZ DEFAULT NOW()
);

CREATE INDEX IF NOT EXISTS ix_payments_user_id ON payments(user_id);
CREATE INDEX IF NOT EXISTS ix_payments_mentor_user_id ON payments(mentor_user_id);
CREATE INDEX IF NOT EXISTS ix_payments_item_id ON payments(item_id);
