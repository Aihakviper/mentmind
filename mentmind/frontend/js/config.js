// Central API base URL for MentMinds frontend.
// Auto-detects local development vs deployed environments, with optional meta/localStorage override.
(function () {
    const metaUrl = document.querySelector('meta[name="mentminds-api-url"]')?.getAttribute('content')?.trim();
    const storedUrl = localStorage.getItem('MENTMINDS_API_URL')?.trim();
    const host = window.location.hostname || '';
    const isLocal = !host || host === 'localhost' || host === '127.0.0.1';

    window.MENTMINDS_API_URL = (
        metaUrl ||
        storedUrl ||
        (isLocal ? 'http://127.0.0.1:8002/api' : 'https://mentminds-api.onrender.com/api')
    ).replace(/\/+$/, '');
})();
