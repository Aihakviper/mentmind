-- Admin Operations: Audit Log table + cleanup of any stale pending mentorship requests aimed at admin accounts

CREATE TABLE IF NOT EXISTS admin_audit_logs (
    id SERIAL PRIMARY KEY,
    admin_id INTEGER NOT NULL REFERENCES users(id) ON DELETE CASCADE,
    action VARCHAR(60) NOT NULL,
    target_type VARCHAR(40) NOT NULL,
    target_id INTEGER,
    summary TEXT NOT NULL,
    created_at TIMESTAMPTZ DEFAULT NOW()
);
CREATE INDEX IF NOT EXISTS ix_admin_audit_logs_action ON admin_audit_logs (action, created_at DESC);

UPDATE mentorship_requests
SET status = 'declined'
WHERE status = 'pending'
  AND mentor_id IN (
      SELECT mp.id
      FROM mentor_profiles mp
      JOIN users u ON u.id = mp.user_id
      WHERE LOWER(u.role) = 'admin'
  );
