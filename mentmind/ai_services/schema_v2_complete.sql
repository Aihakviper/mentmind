-- MentMinds Platform - Complete Database Schema
-- Supports: Users, Mentorship, Classrooms, Forums, Opportunities, Badges

-- ==============================================
-- CORE USER TABLES
-- ==============================================

-- Users table (base for all user types)
CREATE TABLE users (
    user_id SERIAL PRIMARY KEY,
    email VARCHAR(255) UNIQUE NOT NULL,
    password_hash VARCHAR(255) NOT NULL,
    full_name VARCHAR(255) NOT NULL,
    role VARCHAR(20) NOT NULL CHECK (role IN ('mentee', 'mentor', 'partner', 'admin')),
    profile_image_url TEXT,
    bio TEXT,
    location VARCHAR(100),
    linkedin_url TEXT,
    twitter_url TEXT,
    github_url TEXT,
    is_verified BOOLEAN DEFAULT FALSE,
    is_active BOOLEAN DEFAULT TRUE,
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    last_login TIMESTAMP
);

-- Mentee-specific profile
CREATE TABLE mentee_profiles (
    mentee_id SERIAL PRIMARY KEY,
    user_id INT UNIQUE NOT NULL REFERENCES users(user_id) ON DELETE CASCADE,
    current_level VARCHAR(20) CHECK (current_level IN ('beginner', 'intermediate', 'advanced')),
    areas_of_interest TEXT[],  -- ['Technology', 'Design', 'Leadership']
    current_skills TEXT[],
    goals TEXT,
    learning_pace VARCHAR(20) CHECK (learning_pace IN ('slow', 'moderate', 'fast')),
    preferred_mentorship_style VARCHAR(20),
    availability_hours INT DEFAULT 10,
    
    -- Gamification
    total_points INT DEFAULT 0,
    learning_hours DECIMAL(10,2) DEFAULT 0,
    completed_tasks INT DEFAULT 0,
    
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);

-- Mentor-specific profile
CREATE TABLE mentor_profiles (
    mentor_id SERIAL PRIMARY KEY,
    user_id INT UNIQUE NOT NULL REFERENCES users(user_id) ON DELETE CASCADE,
    expertise_areas TEXT[],  -- ['Product Design', 'Engineering']
    skills TEXT[],
    years_of_experience INT NOT NULL CHECK (years_of_experience >= 0),
    current_position VARCHAR(255),
    company VARCHAR(255),
    industry VARCHAR(100),
    mentorship_style VARCHAR(20),
    availability_hours INT DEFAULT 20,
    max_mentees INT DEFAULT 5,
    
    -- Stats
    rating DECIMAL(3,2) DEFAULT 0.0 CHECK (rating >= 0 AND rating <= 5),
    total_mentees INT DEFAULT 0,
    total_sessions INT DEFAULT 0,
    acceptance_rate DECIMAL(5,2) DEFAULT 1.0,
    
    -- Verification
    verification_status VARCHAR(20) DEFAULT 'pending' CHECK (verification_status IN ('pending', 'verified', 'rejected')),
    verified_at TIMESTAMP,
    
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);

-- Partner organizations
CREATE TABLE partner_profiles (
    partner_id SERIAL PRIMARY KEY,
    user_id INT UNIQUE NOT NULL REFERENCES users(user_id) ON DELETE CASCADE,
    organization_name VARCHAR(255) NOT NULL,
    organization_type VARCHAR(100),
    website_url TEXT,
    description TEXT,
    contact_person VARCHAR(255),
    verification_status VARCHAR(20) DEFAULT 'pending',
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);

-- ==============================================
-- MENTORSHIP & MATCHING
-- ==============================================

-- Mentorship connections
CREATE TABLE mentorships (
    mentorship_id SERIAL PRIMARY KEY,
    mentor_id INT NOT NULL REFERENCES mentor_profiles(mentor_id),
    mentee_id INT NOT NULL REFERENCES mentee_profiles(mentee_id),
    
    -- Status tracking
    status VARCHAR(20) DEFAULT 'pending' CHECK (status IN ('pending', 'active', 'completed', 'cancelled')),
    match_score DECIMAL(5,4),  -- AI match score
    
    -- Acceptance
    mentor_accepted BOOLEAN,
    mentee_accepted BOOLEAN,
    
    -- Engagement metrics
    total_sessions INT DEFAULT 0,
    total_hours DECIMAL(10,2) DEFAULT 0,
    last_session_date TIMESTAMP,
    
    -- Ratings
    mentor_rating DECIMAL(3,2),
    mentee_rating DECIMAL(3,2),
    mentor_feedback TEXT,
    mentee_feedback TEXT,
    
    -- Timestamps
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    started_at TIMESTAMP,
    completed_at TIMESTAMP,
    
    UNIQUE(mentor_id, mentee_id)
);

-- Sessions/meetings
CREATE TABLE sessions (
    session_id SERIAL PRIMARY KEY,
    mentorship_id INT NOT NULL REFERENCES mentorships(mentorship_id),
    
    -- Schedule
    scheduled_date TIMESTAMP NOT NULL,
    duration_minutes INT DEFAULT 60,
    status VARCHAR(20) DEFAULT 'scheduled' CHECK (status IN ('scheduled', 'completed', 'cancelled', 'no-show')),
    
    -- Details
    title VARCHAR(255),
    agenda TEXT,
    notes TEXT,
    homework TEXT,
    
    -- Ratings
    rating DECIMAL(3,2),
    feedback TEXT,
    
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    completed_at TIMESTAMP
);

-- ==============================================
-- MESSAGING & CHAT
-- ==============================================

-- Conversations
CREATE TABLE conversations (
    conversation_id SERIAL PRIMARY KEY,
    mentorship_id INT REFERENCES mentorships(mentorship_id),
    
    -- Participants (can be null for group chats)
    participant_1 INT NOT NULL REFERENCES users(user_id),
    participant_2 INT REFERENCES users(user_id),
    
    conversation_type VARCHAR(20) DEFAULT 'direct' CHECK (conversation_type IN ('direct', 'group', 'ai_mentor')),
    
    last_message_at TIMESTAMP,
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);

-- Messages
CREATE TABLE messages (
    message_id SERIAL PRIMARY KEY,
    conversation_id INT NOT NULL REFERENCES conversations(conversation_id),
    sender_id INT NOT NULL REFERENCES users(user_id),
    
    message_text TEXT NOT NULL,
    message_type VARCHAR(20) DEFAULT 'text' CHECK (message_type IN ('text', 'file', 'image', 'system')),
    file_url TEXT,
    
    is_read BOOLEAN DEFAULT FALSE,
    read_at TIMESTAMP,
    
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);

-- AI Mentor chat (separate for AI interactions)
CREATE TABLE ai_mentor_chats (
    chat_id SERIAL PRIMARY KEY,
    user_id INT NOT NULL REFERENCES users(user_id),
    message TEXT NOT NULL,
    response TEXT,
    context JSONB,  -- Store conversation context
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);

-- ==============================================
-- LEARNING & CLASSROOMS
-- ==============================================

-- Classrooms/Courses
CREATE TABLE classrooms (
    classroom_id SERIAL PRIMARY KEY,
    creator_id INT NOT NULL REFERENCES users(user_id),
    
    title VARCHAR(255) NOT NULL,
    description TEXT,
    cover_image_url TEXT,
    category VARCHAR(100),
    difficulty_level VARCHAR(20) CHECK (difficulty_level IN ('beginner', 'intermediate', 'advanced')),
    
    -- Duration & structure
    estimated_hours INT,
    total_modules INT DEFAULT 0,
    
    -- Enrollment
    enrollment_type VARCHAR(20) DEFAULT 'open' CHECK (enrollment_type IN ('open', 'approval', 'closed')),
    max_participants INT,
    current_participants INT DEFAULT 0,
    
    -- Status
    status VARCHAR(20) DEFAULT 'draft' CHECK (status IN ('draft', 'published', 'archived')),
    
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    published_at TIMESTAMP,
    updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);

-- Modules within classrooms
CREATE TABLE modules (
    module_id SERIAL PRIMARY KEY,
    classroom_id INT NOT NULL REFERENCES classrooms(classroom_id) ON DELETE CASCADE,
    
    title VARCHAR(255) NOT NULL,
    description TEXT,
    order_index INT NOT NULL,
    
    -- Content
    content_type VARCHAR(20) CHECK (content_type IN ('video', 'text', 'quiz', 'assignment', 'discussion')),
    content_url TEXT,
    content_text TEXT,
    estimated_minutes INT,
    
    -- Requirements
    is_required BOOLEAN DEFAULT TRUE,
    prerequisite_module_id INT REFERENCES modules(module_id),
    
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);

-- Student enrollments
CREATE TABLE classroom_enrollments (
    enrollment_id SERIAL PRIMARY KEY,
    classroom_id INT NOT NULL REFERENCES classrooms(classroom_id),
    user_id INT NOT NULL REFERENCES users(user_id),
    
    enrollment_date TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    completion_date TIMESTAMP,
    progress_percentage INT DEFAULT 0 CHECK (progress_percentage >= 0 AND progress_percentage <= 100),
    
    status VARCHAR(20) DEFAULT 'active' CHECK (status IN ('active', 'completed', 'dropped')),
    
    UNIQUE(classroom_id, user_id)
);

-- Module progress tracking
CREATE TABLE module_progress (
    progress_id SERIAL PRIMARY KEY,
    enrollment_id INT NOT NULL REFERENCES classroom_enrollments(enrollment_id),
    module_id INT NOT NULL REFERENCES modules(module_id),
    
    status VARCHAR(20) DEFAULT 'not_started' CHECK (status IN ('not_started', 'in_progress', 'completed')),
    time_spent_minutes INT DEFAULT 0,
    completed_at TIMESTAMP,
    
    -- For quizzes/assignments
    score DECIMAL(5,2),
    attempts INT DEFAULT 0,
    
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    
    UNIQUE(enrollment_id, module_id)
);

-- ==============================================
-- DISCUSSION FORUM
-- ==============================================

-- Forum categories
CREATE TABLE forum_categories (
    category_id SERIAL PRIMARY KEY,
    name VARCHAR(100) NOT NULL,
    description TEXT,
    icon VARCHAR(50),
    order_index INT,
    is_active BOOLEAN DEFAULT TRUE,
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);

-- Forum topics/threads
CREATE TABLE forum_topics (
    topic_id SERIAL PRIMARY KEY,
    category_id INT NOT NULL REFERENCES forum_categories(category_id),
    author_id INT NOT NULL REFERENCES users(user_id),
    
    title VARCHAR(255) NOT NULL,
    content TEXT NOT NULL,
    tags TEXT[],
    
    -- Engagement
    view_count INT DEFAULT 0,
    reply_count INT DEFAULT 0,
    like_count INT DEFAULT 0,
    
    -- Status
    is_pinned BOOLEAN DEFAULT FALSE,
    is_locked BOOLEAN DEFAULT FALSE,
    is_answered BOOLEAN DEFAULT FALSE,
    
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    last_activity TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);

-- Forum replies
CREATE TABLE forum_replies (
    reply_id SERIAL PRIMARY KEY,
    topic_id INT NOT NULL REFERENCES forum_topics(topic_id) ON DELETE CASCADE,
    author_id INT NOT NULL REFERENCES users(user_id),
    parent_reply_id INT REFERENCES forum_replies(reply_id),  -- For nested replies
    
    content TEXT NOT NULL,
    like_count INT DEFAULT 0,
    is_best_answer BOOLEAN DEFAULT FALSE,
    
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);

-- Forum likes
CREATE TABLE forum_likes (
    like_id SERIAL PRIMARY KEY,
    user_id INT NOT NULL REFERENCES users(user_id),
    topic_id INT REFERENCES forum_topics(topic_id),
    reply_id INT REFERENCES forum_replies(reply_id),
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    
    CHECK ((topic_id IS NOT NULL AND reply_id IS NULL) OR (topic_id IS NULL AND reply_id IS NOT NULL))
);

-- ==============================================
-- OPPORTUNITIES HUB
-- ==============================================

-- Job/opportunity listings
CREATE TABLE opportunities (
    opportunity_id SERIAL PRIMARY KEY,
    posted_by INT NOT NULL REFERENCES users(user_id),
    
    title VARCHAR(255) NOT NULL,
    company VARCHAR(255),
    opportunity_type VARCHAR(50) CHECK (opportunity_type IN ('job', 'internship', 'volunteer', 'project', 'event')),
    category VARCHAR(100),
    
    description TEXT NOT NULL,
    requirements TEXT,
    responsibilities TEXT,
    benefits TEXT,
    
    -- Location
    location VARCHAR(255),
    remote_option BOOLEAN DEFAULT FALSE,
    
    -- Compensation
    salary_range VARCHAR(100),
    is_paid BOOLEAN,
    
    -- Application
    application_url TEXT,
    application_deadline TIMESTAMP,
    
    -- Engagement
    view_count INT DEFAULT 0,
    application_count INT DEFAULT 0,
    
    -- Status
    status VARCHAR(20) DEFAULT 'active' CHECK (status IN ('active', 'closed', 'filled')),
    
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    expires_at TIMESTAMP
);

-- Opportunity applications
CREATE TABLE opportunity_applications (
    application_id SERIAL PRIMARY KEY,
    opportunity_id INT NOT NULL REFERENCES opportunities(opportunity_id),
    user_id INT NOT NULL REFERENCES users(user_id),
    
    cover_letter TEXT,
    resume_url TEXT,
    status VARCHAR(20) DEFAULT 'pending' CHECK (status IN ('pending', 'reviewed', 'shortlisted', 'rejected', 'accepted')),
    
    applied_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    reviewed_at TIMESTAMP,
    
    UNIQUE(opportunity_id, user_id)
);

-- ==============================================
-- GAMIFICATION & BADGES
-- ==============================================

-- Badge definitions
CREATE TABLE badge_definitions (
    badge_id SERIAL PRIMARY KEY,
    name VARCHAR(100) NOT NULL,
    description TEXT,
    icon_url TEXT,
    category VARCHAR(50),  -- 'learning', 'mentorship', 'community'
    
    -- Criteria
    required_action VARCHAR(100),  -- 'complete_10_hours', 'mentor_5_people'
    required_count INT DEFAULT 1,
    points_value INT DEFAULT 0,
    
    rarity VARCHAR(20) CHECK (rarity IN ('common', 'rare', 'epic', 'legendary')),
    
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);

-- User badges (earned)
CREATE TABLE user_badges (
    user_badge_id SERIAL PRIMARY KEY,
    user_id INT NOT NULL REFERENCES users(user_id),
    badge_id INT NOT NULL REFERENCES badge_definitions(badge_id),
    
    earned_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    progress_count INT DEFAULT 0,
    
    UNIQUE(user_id, badge_id)
);

-- Points transactions
CREATE TABLE point_transactions (
    transaction_id SERIAL PRIMARY KEY,
    user_id INT NOT NULL REFERENCES users(user_id),
    
    points_change INT NOT NULL,  -- Can be positive or negative
    reason VARCHAR(255),
    reference_type VARCHAR(50),  -- 'session_completed', 'badge_earned', etc.
    reference_id INT,
    
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);

-- ==============================================
-- NOTIFICATIONS
-- ==============================================

CREATE TABLE notifications (
    notification_id SERIAL PRIMARY KEY,
    user_id INT NOT NULL REFERENCES users(user_id),
    
    type VARCHAR(50) NOT NULL,  -- 'new_message', 'session_reminder', 'badge_earned'
    title VARCHAR(255) NOT NULL,
    message TEXT,
    
    -- Links
    action_url TEXT,
    action_text VARCHAR(100),
    
    -- Status
    is_read BOOLEAN DEFAULT FALSE,
    read_at TIMESTAMP,
    
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);

-- ==============================================
-- INDEXES FOR PERFORMANCE
-- ==============================================

-- Users
CREATE INDEX idx_users_email ON users(email);
CREATE INDEX idx_users_role ON users(role);
CREATE INDEX idx_users_active ON users(is_active);

-- Mentorships
CREATE INDEX idx_mentorships_mentor ON mentorships(mentor_id);
CREATE INDEX idx_mentorships_mentee ON mentorships(mentee_id);
CREATE INDEX idx_mentorships_status ON mentorships(status);

-- Classrooms
CREATE INDEX idx_classrooms_status ON classrooms(status);
CREATE INDEX idx_classrooms_category ON classrooms(category);
CREATE INDEX idx_classroom_enrollments_user ON classroom_enrollments(user_id);

-- Forum
CREATE INDEX idx_forum_topics_category ON forum_topics(category_id);
CREATE INDEX idx_forum_topics_author ON forum_topics(author_id);
CREATE INDEX idx_forum_replies_topic ON forum_replies(topic_id);

-- Opportunities
CREATE INDEX idx_opportunities_type ON opportunities(opportunity_type);
CREATE INDEX idx_opportunities_status ON opportunities(status);

-- Notifications
CREATE INDEX idx_notifications_user ON notifications(user_id);
CREATE INDEX idx_notifications_unread ON notifications(user_id, is_read);

-- GIN indexes for arrays
CREATE INDEX idx_mentee_interests ON mentee_profiles USING GIN(areas_of_interest);
CREATE INDEX idx_mentor_expertise ON mentor_profiles USING GIN(expertise_areas);

-- ==============================================
-- VIEWS FOR COMMON QUERIES
-- ==============================================

-- Active mentorships with user details
CREATE VIEW active_mentorships_view AS
SELECT 
    m.*,
    u1.full_name as mentor_name,
    u1.email as mentor_email,
    u2.full_name as mentee_name,
    u2.email as mentee_email
FROM mentorships m
JOIN mentor_profiles mp ON m.mentor_id = mp.mentor_id
JOIN users u1 ON mp.user_id = u1.user_id
JOIN mentee_profiles mep ON m.mentee_id = mep.mentee_id
JOIN users u2 ON mep.user_id = u2.user_id
WHERE m.status = 'active';

-- User dashboard stats
CREATE VIEW user_dashboard_stats AS
SELECT 
    u.user_id,
    u.full_name,
    u.role,
    COALESCE(mep.total_points, 0) as points,
    COALESCE(mep.learning_hours, 0) as learning_hours,
    COALESCE(mep.completed_tasks, 0) as completed_tasks,
    COUNT(DISTINCT ub.badge_id) as badges_earned
FROM users u
LEFT JOIN mentee_profiles mep ON u.user_id = mep.user_id
LEFT JOIN user_badges ub ON u.user_id = ub.user_id
GROUP BY u.user_id, u.full_name, u.role, mep.total_points, mep.learning_hours, mep.completed_tasks;

-- ==============================================
-- SAMPLE DATA SEED (for testing)
-- ==============================================

-- Will be in separate seed script
