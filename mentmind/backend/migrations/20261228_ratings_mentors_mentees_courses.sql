-- Direct Mentor Ratings, Mentor-to-Mentee Ratings, and Course Ratings
CREATE TABLE IF NOT EXISTS mentor_ratings (
    id SERIAL PRIMARY KEY,
    mentor_id INTEGER NOT NULL REFERENCES mentor_profiles(id),
    mentee_user_id INTEGER NOT NULL REFERENCES users(id),
    rating INTEGER NOT NULL,
    feedback TEXT,
    created_at TIMESTAMPTZ DEFAULT NOW(),
    updated_at TIMESTAMPTZ DEFAULT NOW(),
    CONSTRAINT uq_mentor_mentee_rating UNIQUE (mentor_id, mentee_user_id)
);

CREATE TABLE IF NOT EXISTS mentee_ratings (
    id SERIAL PRIMARY KEY,
    mentor_user_id INTEGER NOT NULL REFERENCES users(id),
    mentee_user_id INTEGER NOT NULL REFERENCES users(id),
    rating INTEGER NOT NULL,
    feedback TEXT,
    created_at TIMESTAMPTZ DEFAULT NOW(),
    updated_at TIMESTAMPTZ DEFAULT NOW(),
    CONSTRAINT uq_mentor_rates_mentee UNIQUE (mentor_user_id, mentee_user_id)
);

CREATE TABLE IF NOT EXISTS course_reviews (
    id SERIAL PRIMARY KEY,
    course_id INTEGER NOT NULL REFERENCES courses(id),
    user_id INTEGER NOT NULL REFERENCES users(id),
    rating INTEGER NOT NULL,
    review_text TEXT,
    created_at TIMESTAMPTZ DEFAULT NOW(),
    updated_at TIMESTAMPTZ DEFAULT NOW(),
    CONSTRAINT uq_course_user_review UNIQUE (course_id, user_id)
);

CREATE INDEX IF NOT EXISTS ix_mentor_ratings_mentor_id ON mentor_ratings(mentor_id);
CREATE INDEX IF NOT EXISTS ix_mentee_ratings_mentee_user_id ON mentee_ratings(mentee_user_id);
CREATE INDEX IF NOT EXISTS ix_course_reviews_course_id ON course_reviews(course_id);
