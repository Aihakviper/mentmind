-- Classroom Q&A / Mentor Announcements table
CREATE TABLE IF NOT EXISTS course_posts (
    id SERIAL PRIMARY KEY,
    course_id INTEGER NOT NULL REFERENCES courses(id),
    user_id INTEGER NOT NULL REFERENCES users(id),
    module_id INTEGER REFERENCES modules(id),
    content TEXT NOT NULL,
    is_announcement BOOLEAN NOT NULL DEFAULT FALSE,
    created_at TIMESTAMPTZ DEFAULT NOW()
);

CREATE INDEX IF NOT EXISTS ix_course_posts_course_id ON course_posts(course_id);
CREATE INDEX IF NOT EXISTS ix_course_posts_user_id ON course_posts(user_id);
