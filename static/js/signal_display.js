/**
 * signal_display.js
 * Polls /api/signal/decision every 2 seconds and updates the dashboard UI.
 * Can be imported standalone on any page that has the lane card markup.
 */

(function () {
    'use strict';

    const POLL_INTERVAL_MS = 2000;

    async function fetchDecision() {
        const res = await fetch('/api/signal/decision');
        if (!res.ok) throw new Error('HTTP ' + res.status);
        return res.json();
    }

    function dispatch(data) {
        // Fire a custom event so any page can listen
        window.dispatchEvent(new CustomEvent('signalDecision', { detail: data }));
    }

    async function poll() {
        try {
            const data = await fetchDecision();
            dispatch(data);
        } catch (e) {
            console.warn('[signal_display] poll error:', e.message);
        }
    }

    // Start polling immediately
    poll();
    setInterval(poll, POLL_INTERVAL_MS);

    // Expose for manual trigger
    window.signalDisplay = { poll, fetchDecision };
})();
