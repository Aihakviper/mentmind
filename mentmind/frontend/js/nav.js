/* ==========================================================================
   MentMinds Shared Navigation Sidebar
   Single source of truth across all authenticated pages.
   Clean monochrome stroke SVG icons — zero emojis.
   ========================================================================== */
(function () {
    const ICONS = {
        dashboard: '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-linecap="round" stroke-linejoin="round"><rect x="3" y="3" width="7" height="7" rx="1"/><rect x="14" y="3" width="7" height="7" rx="1"/><rect x="3" y="14" width="7" height="7" rx="1"/><rect x="14" y="14" width="7" height="7" rx="1"/></svg>',
        mentors: '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-linecap="round" stroke-linejoin="round"><path d="M16 21v-2a4 4 0 0 0-4-4H6a4 4 0 0 0-4 4v2"/><circle cx="9" cy="7" r="4"/><path d="M22 21v-2a4 4 0 0 0-3-3.87"/><path d="M16 3.13a4 4 0 0 1 0 7.75"/></svg>',
        matching: '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-linecap="round" stroke-linejoin="round"><circle cx="11" cy="11" r="7"/><path d="m21 21-4.35-4.35"/></svg>',
        ai: '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-linecap="round" stroke-linejoin="round"><path d="M21 15a2 2 0 0 1-2 2H7l-4 4V5a2 2 0 0 1 2-2h14a2 2 0 0 1 2 2z"/></svg>',
        classrooms: '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-linecap="round" stroke-linejoin="round"><path d="M2 3h6a4 4 0 0 1 4 4v14a3 3 0 0 0-3-3H2z"/><path d="M22 3h-6a4 4 0 0 0-4 4v14a3 3 0 0 1 3-3h7z"/></svg>',
        resources: '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-linecap="round" stroke-linejoin="round"><path d="M4 20h16a2 2 0 0 0 2-2V8a2 2 0 0 0-2-2h-7.93a2 2 0 0 1-1.66-.9l-.82-1.2A2 2 0 0 0 7.93 3H4a2 2 0 0 0-2 2v13c0 1.1.9 2 2 2z"/></svg>',
        opportunities: '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-linecap="round" stroke-linejoin="round"><rect x="2" y="7" width="20" height="14" rx="2"/><path d="M16 21V5a2 2 0 0 0-2-2h-4a2 2 0 0 0-2 2v16"/></svg>',
        community: '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-linecap="round" stroke-linejoin="round"><path d="M17 8h1a4 4 0 1 1 0 8h-1"/><path d="M3 8h14v9a4 4 0 0 1-4 4H7a4 4 0 0 1-4-4Z"/><line x1="6" y1="2" x2="6" y2="4"/><line x1="10" y1="2" x2="10" y2="4"/><line x1="14" y1="2" x2="14" y2="4"/></svg>',
        requests: '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-linecap="round" stroke-linejoin="round"><polyline points="22 12 16 12 14 15 10 15 8 12 2 12"/><path d="M5.45 5.11 2 12v6a2 2 0 0 0 2 2h16a2 2 0 0 0 2-2v-6l-3.45-6.89A2 2 0 0 0 16.76 4H7.24a2 2 0 0 0-1.79 1.11z"/></svg>',
        sessions: '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-linecap="round" stroke-linejoin="round"><rect x="3" y="4" width="18" height="18" rx="2"/><line x1="16" y1="2" x2="16" y2="6"/><line x1="8" y1="2" x2="8" y2="6"/><line x1="3" y1="10" x2="21" y2="10"/></svg>',
        messages: '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-linecap="round" stroke-linejoin="round"><path d="M4 4h16c1.1 0 2 .9 2 2v12c0 1.1-.9 2-2 2H4c-1.1 0-2-.9-2-2V6c0-1.1.9-2 2-2z"/><polyline points="22,6 12,13 2,6"/></svg>',
        profile: '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-linecap="round" stroke-linejoin="round"><path d="M20 21v-2a4 4 0 0 0-4-4H8a4 4 0 0 0-4 4v2"/><circle cx="12" cy="7" r="4"/></svg>',
        admin: '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-linecap="round" stroke-linejoin="round"><path d="M12 22s8-4 8-10V5l-8-3-8 3v7c0 6 8 10 8 10z"/><path d="m9 12 2 2 4-4"/></svg>',
        logout: '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-linecap="round" stroke-linejoin="round"><path d="M9 21H5a2 2 0 0 1-2-2V5a2 2 0 0 1 2-2h4"/><polyline points="16 17 21 12 16 7"/><line x1="21" y1="12" x2="9" y2="12"/></svg>',
        menu: '<svg viewBox="0 0 24 24" width="18" height="18" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round"><line x1="3" y1="6" x2="21" y2="6"/><line x1="3" y1="12" x2="21" y2="12"/><line x1="3" y1="18" x2="21" y2="18"/></svg>',
        collapse: '<svg viewBox="0 0 24 24" width="16" height="16" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><polyline points="15 18 9 12 15 6"/></svg>',
    };

    function getUser() {
        try {
            return JSON.parse(localStorage.getItem('user') || '{}');
        } catch {
            return {};
        }
    }

    function isMentorUser(user) {
        const role = (user.role || '').toLowerCase();
        return role === 'mentor' || role === 'admin' || localStorage.getItem('activeDashboard') === 'mentor';
    }

    function initials(name) {
        return String(name || 'U')
            .split(/\s+/)
            .filter(Boolean)
            .slice(0, 2)
            .map(part => part[0].toUpperCase())
            .join('');
    }

    function escapeText(str) {
        return String(str || '').replace(/[&<>"']/g, ch => ({
            '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#039;'
        }[ch]));
    }

    async function signOut() {
        const token = localStorage.getItem('accessToken');
        const api = window.MENTMINDS_API_URL || 'http://127.0.0.1:8002/api';
        try {
            if (token) {
                await fetch(`${api}/auth/logout`, {
                    method: 'POST',
                    headers: { 'Authorization': `Bearer ${token}` },
                });
            }
        } catch {
            // Clear local session regardless of network failure
        } finally {
            localStorage.removeItem('accessToken');
            localStorage.removeItem('refreshToken');
            localStorage.removeItem('user');
            localStorage.removeItem('activeDashboard');
            window.location.href = 'login.html';
        }
    }

    function mount() {
        const page = (window.location.pathname.split('/').pop() || '').toLowerCase();
        const user = getUser();
        const role = (user.role || '').toLowerCase();
        const isAdmin = role === 'admin';
        const isPartner = role === 'partner';
        const mentor = isMentorUser(user);

        document.body.classList.add('mm-has-sidebar');
        if (page === 'ai_mentor.html') {
            document.body.classList.add('mm-chat-page');
        }

        const primaryLinks = isAdmin
            ? [
                { label: 'Verification', href: 'admin.html', icon: 'admin', match: ['admin.html'] },
                { label: 'Partner Hub', href: 'partner_dashboard.html', icon: 'opportunities', match: ['partner_dashboard.html'] },
                { label: 'Mentors', href: 'discovery.html', icon: 'mentors', match: ['discovery.html'] },
                { label: 'Classrooms', href: 'classrooms.html', icon: 'classrooms', match: ['classrooms.html', 'classroom_detail.html'] },
                { label: 'Resources', href: 'resources.html', icon: 'resources', match: ['resources.html'] },
                { label: 'Opportunities', href: 'opportunities.html', icon: 'opportunities', match: ['opportunities.html'] },
                { label: 'Community', href: 'forum.html', icon: 'community', match: ['forum.html', 'forum_topic.html'] },
            ]
            : isPartner
            ? [
                { label: 'Partner Hub', href: 'partner_dashboard.html', icon: 'dashboard', match: ['partner_dashboard.html'] },
                { label: 'Opportunities', href: 'opportunities.html', icon: 'opportunities', match: ['opportunities.html'] },
                { label: 'Community', href: 'forum.html', icon: 'community', match: ['forum.html', 'forum_topic.html'] },
                { label: 'Profile', href: 'profile.html', icon: 'profile', match: ['profile.html'] },
            ]
            : mentor
            ? [
                { label: 'Dashboard', href: 'mentor_dashboard.html', icon: 'dashboard', match: ['mentor_dashboard.html'] },
                { label: 'Requests', href: 'mentor_dashboard.html#incomingRequestsCard', icon: 'requests', match: [] },
                { label: 'Sessions', href: 'sessions.html', icon: 'sessions', match: ['sessions.html'] },
                { label: 'Messages', href: 'messages.html', icon: 'messages', match: ['messages.html'] },
                { label: 'AI Mentor', href: 'ai_mentor.html', icon: 'ai', match: ['ai_mentor.html'] },
                { label: 'Classrooms', href: 'classrooms.html', icon: 'classrooms', match: ['classrooms.html', 'classroom_detail.html'] },
                { label: 'Resources', href: 'resources.html', icon: 'resources', match: ['resources.html'] },
                { label: 'Opportunities', href: 'opportunities.html', icon: 'opportunities', match: ['opportunities.html'] },
                { label: 'Community', href: 'forum.html', icon: 'community', match: ['forum.html', 'forum_topic.html'] },
                { label: 'Profile', href: 'profile.html', icon: 'profile', match: ['profile.html'] },
            ]
            : [
                { label: 'Dashboard', href: 'dashboard.html', icon: 'dashboard', match: ['dashboard.html'] },
                { label: 'Mentors', href: 'discovery.html', icon: 'mentors', match: ['discovery.html'] },
                { label: 'Sessions', href: 'sessions.html', icon: 'sessions', match: ['sessions.html'] },
                { label: 'Messages', href: 'messages.html', icon: 'messages', match: ['messages.html'] },
                { label: 'AI Mentor', href: 'ai_mentor.html', icon: 'ai', match: ['ai_mentor.html'] },
                { label: 'Classrooms', href: 'classrooms.html', icon: 'classrooms', match: ['classrooms.html', 'classroom_detail.html'] },
                { label: 'Resources', href: 'resources.html', icon: 'resources', match: ['resources.html'] },
                { label: 'Opportunities', href: 'opportunities.html', icon: 'opportunities', match: ['opportunities.html'] },
                { label: 'Community', href: 'forum.html', icon: 'community', match: ['forum.html', 'forum_topic.html'] },
                { label: 'Profile', href: 'profile.html', icon: 'profile', match: ['profile.html'] },
            ];

        const navHtml = primaryLinks.map(item => {
            const active = item.match.includes(page) ? ' active' : '';
            return `<a class="mm-nav-link${active}" href="${item.href}" title="${item.label}">${ICONS[item.icon]}<span>${item.label}</span></a>`;
        }).join('');

        const homeHref = isAdmin ? 'admin.html' : (isPartner ? 'partner_dashboard.html' : (mentor ? 'mentor_dashboard.html' : 'dashboard.html'));
        const displayName = user.full_name || 'Guest';
        const displayRole = isAdmin ? 'Admin' : (isPartner ? 'Partner' : (mentor ? 'Mentor' : 'Mentee'));

        // Restore persisted desktop collapse preference
        const isCollapsed = localStorage.getItem('mm_sidebar_collapsed') === '1';
        if (isCollapsed && window.innerWidth > 960) {
            document.body.classList.add('mm-sidebar-collapsed');
        }

        // Mobile bar
        const mobileBar = document.createElement('div');
        mobileBar.className = 'mm-mobile-bar';
        mobileBar.innerHTML = `
            <a class="mm-mobile-brand" href="${homeHref}">
                <img src="src/images/header-logo.svg" alt="MentMinds">
                <span>MentMinds</span>
            </a>
            <button type="button" class="mm-menu-btn" aria-label="Toggle navigation">${ICONS.menu}</button>
        `;

        // Backdrop
        const backdrop = document.createElement('div');
        backdrop.className = 'mm-backdrop';

        // Sidebar
        const aside = document.createElement('aside');
        aside.className = 'mm-sidebar';
        aside.setAttribute('aria-label', 'Primary navigation');
        aside.innerHTML = `
            <div class="mm-brand-row">
                <a class="mm-brand" href="${homeHref}" title="MentMinds">
                    <img src="src/images/header-logo.svg" alt="MentMinds">
                    <span class="mm-brand-text">MentMinds</span>
                </a>
                <button type="button" class="mm-collapse-btn" aria-label="Toggle sidebar" title="Collapse sidebar">${ICONS.collapse}</button>
            </div>
            <div class="mm-nav-group">
                <div class="mm-nav-label">Workspace</div>
                ${navHtml}
            </div>
            <div class="mm-sidebar-footer">
                <div class="mm-user-row" title="${escapeText(displayName)} (${displayRole})">
                    <div class="mm-user-avatar">${escapeText(initials(displayName))}</div>
                    <div class="mm-user-meta">
                        <div class="mm-user-name">${escapeText(displayName)}</div>
                        <div class="mm-user-role">${displayRole}</div>
                    </div>
                </div>
                <button type="button" class="mm-signout-btn" title="Sign out">${ICONS.logout}<span>Sign out</span></button>
            </div>
        `;

        document.body.prepend(aside);
        document.body.prepend(backdrop);
        document.body.prepend(mobileBar);

        const collapseBtn = aside.querySelector('.mm-collapse-btn');
        function syncCollapseTitle() {
            const collapsed = document.body.classList.contains('mm-sidebar-collapsed');
            collapseBtn.setAttribute('title', collapsed ? 'Expand sidebar' : 'Collapse sidebar');
            collapseBtn.setAttribute('aria-expanded', collapsed ? 'false' : 'true');
        }
        syncCollapseTitle();

        collapseBtn.addEventListener('click', () => {
            if (window.innerWidth <= 960) {
                aside.classList.remove('open');
                backdrop.classList.remove('open');
                return;
            }
            const collapsed = document.body.classList.toggle('mm-sidebar-collapsed');
            localStorage.setItem('mm_sidebar_collapsed', collapsed ? '1' : '0');
            syncCollapseTitle();
        });

        const toggleBtn = mobileBar.querySelector('.mm-menu-btn');
        toggleBtn.addEventListener('click', () => {
            aside.classList.toggle('open');
            backdrop.classList.toggle('open');
        });
        backdrop.addEventListener('click', () => {
            aside.classList.remove('open');
            backdrop.classList.remove('open');
        });
        aside.querySelector('.mm-signout-btn').addEventListener('click', signOut);

        // Show resend-verification banner across all logged-in pages if email is unverified
        if (localStorage.getItem('accessToken') && user && user.email && user.is_verified === false) {
            mountEmailVerificationBanner(user);
        }

        // Load live unread/pending counts into sidebar nav pills
        if (localStorage.getItem('accessToken')) {
            loadLiveNavBadges(aside, role);
        }

        // Keep existing page logout() calls consistent if not already defined
        window.mmSignOut = signOut;
    }

    function setNavBadge(aside, hrefPrefix, count) {
        if (!count || count <= 0) return;
        const link = aside.querySelector(`a.mm-nav-link[href^="${hrefPrefix}"]`);
        if (!link) return;
        let badge = link.querySelector('.mm-nav-badge');
        if (!badge) {
            badge = document.createElement('span');
            badge.className = 'mm-nav-badge';
            link.appendChild(badge);
        }
        badge.textContent = count > 99 ? '99+' : String(count);
    }

    async function loadLiveNavBadges(aside, role) {
        const api = window.MENTMINDS_API_URL || 'http://127.0.0.1:8002/api';
        const token = localStorage.getItem('accessToken');
        if (!token) return;
        const headers = { 'Authorization': `Bearer ${token}` };

        try {
            const calls = [
                fetch(`${api}/messages/unread-count`, { headers }).then(r => (r.ok ? r.json() : null)).catch(() => null),
                fetch(`${api}/sessions/me?status=requested`, { headers }).then(r => (r.ok ? r.json() : null)).catch(() => null),
            ];
            if (role === 'mentor') {
                calls.push(
                    fetch(`${api}/mentors/connections/me`, { headers }).then(r => (r.ok ? r.json() : null)).catch(() => null)
                );
            }
            const [unreadData, pendingSessions, connections] = await Promise.all(calls);
            if (unreadData && unreadData.unread_count > 0) {
                setNavBadge(aside, 'messages.html', unreadData.unread_count);
            }
            if (Array.isArray(pendingSessions) && pendingSessions.length > 0) {
                setNavBadge(aside, 'sessions.html', pendingSessions.length);
            }
            if (connections && Array.isArray(connections.received)) {
                const pendingReqs = connections.received.filter(r => r.status === 'pending').length;
                if (pendingReqs > 0) {
                    setNavBadge(aside, 'mentor_dashboard.html#incomingRequestsCard', pendingReqs);
                }
            }
        } catch {
            // Silent fail — sidebar navigation stays usable offline
        }
    }

    function mountEmailVerificationBanner(user) {
        const api = window.MENTMINDS_API_URL || 'http://127.0.0.1:8002/api';
        const token = localStorage.getItem('accessToken');
        const banner = document.createElement('div');
        banner.className = 'mm-verify-banner';
        banner.setAttribute('role', 'status');
        banner.innerHTML = `
            <div class="mm-verify-text">
                <strong>Email not verified:</strong>
                <span>Please verify <strong>${escapeText(user.email)}</strong> to secure your account.</span>
                <span class="mm-verify-feedback" id="mmVerifyFeedback"></span>
            </div>
            <div class="mm-verify-actions">
                <button type="button" class="mm-verify-btn" id="mmResendVerifyBtn">Resend verification email</button>
                <button type="button" class="mm-verify-dismiss" id="mmDismissVerifyBtn" aria-label="Dismiss notice">Dismiss</button>
            </div>
        `;
        const mobileEl = document.querySelector('.mm-mobile-bar');
        if (mobileEl) {
            mobileEl.insertAdjacentElement('afterend', banner);
        } else {
            document.body.prepend(banner);
        }

        const resendBtn = banner.querySelector('#mmResendVerifyBtn');
        const dismissBtn = banner.querySelector('#mmDismissVerifyBtn');
        const feedbackEl = banner.querySelector('#mmVerifyFeedback');

        dismissBtn.addEventListener('click', () => banner.remove());

        resendBtn.addEventListener('click', async () => {
            resendBtn.disabled = true;
            resendBtn.textContent = 'Sending...';
            feedbackEl.textContent = '';
            try {
                const res = await fetch(`${api}/auth/resend-verification`, {
                    method: 'POST',
                    headers: { 'Content-Type': 'application/json' },
                    body: JSON.stringify({ email: user.email }),
                });
                const data = await res.json().catch(() => null);
                if (!res.ok) {
                    const detail = typeof data?.detail === 'string'
                        ? data.detail
                        : (Array.isArray(data?.detail) ? data.detail.map(i => i.msg).join('. ') : 'Failed to send email.');
                    throw new Error(detail);
                }
                feedbackEl.textContent = 'Verification email sent. Check your inbox and spam folder.';
                let remaining = 60;
                resendBtn.textContent = `Resend in ${remaining}s`;
                const timer = setInterval(() => {
                    remaining -= 1;
                    if (remaining <= 0) {
                        clearInterval(timer);
                        resendBtn.disabled = false;
                        resendBtn.textContent = 'Resend verification email';
                    } else {
                        resendBtn.textContent = `Resend in ${remaining}s`;
                    }
                }, 1000);
            } catch (err) {
                feedbackEl.textContent = err.message || 'Could not resend verification email.';
                resendBtn.disabled = false;
                resendBtn.textContent = 'Resend verification email';
            }
        });

        // Silently refresh /auth/me so banner disappears automatically once verified
        if (token) {
            fetch(`${api}/auth/me`, { headers: { 'Authorization': `Bearer ${token}` } })
                .then(r => (r.ok ? r.json() : null))
                .then(fresh => {
                    if (fresh && fresh.is_verified) {
                        localStorage.setItem('user', JSON.stringify(fresh));
                        banner.remove();
                    }
                })
                .catch(() => {});
        }
    }

    if (document.readyState === 'loading') {
        document.addEventListener('DOMContentLoaded', mount);
    } else {
        mount();
    }
})();
