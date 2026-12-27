BEGIN;

ALTER TABLE courses
    ADD COLUMN IF NOT EXISTS created_by INTEGER;

DO $$
BEGIN
    IF NOT EXISTS (
        SELECT 1
        FROM pg_constraint
        WHERE conname = 'fk_courses_created_by_users'
    ) THEN
        ALTER TABLE courses
            ADD CONSTRAINT fk_courses_created_by_users
            FOREIGN KEY (created_by) REFERENCES users(id) ON DELETE SET NULL;
    END IF;
END $$;

CREATE INDEX IF NOT EXISTS idx_courses_created_by ON courses(created_by);

COMMIT;
