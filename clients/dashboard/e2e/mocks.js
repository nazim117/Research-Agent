// e2e/mocks.js — shared Playwright API mock layer.
//
// Why mock the backend?
//   The e2e tests drive the React/Vite dashboard UI (http://localhost:5173).
//   The real chat-agent backend (port 8080) depends on Qdrant, Ollama, and
//   an LLM — spinning all of that up for every UI test is slow and fragile.
//   Instead, Playwright's page.route() intercepts every /api/** request in
//   the browser and returns canned JSON.  This tests the UI logic (state
//   management, rendering, citation display, toast wiring)
//   without the backend running.
//
// Usage in a spec:
//   import { mockApi, FIXTURES } from './mocks.js';
//   test.beforeEach(async ({ page }) => {
//     await mockApi(page);
//   });
//   // Override one endpoint for a specific test:
//   await mockApi(page, {
//     chat: { reply: 'custom reply', citations: [] },
//   });

// ─── Shared test fixtures ─────────────────────────────────────────────────────

const researchStep = (step, fields) => ({
  step, thought: '', tool: null, args: {}, observation: '', error: null,
  prompt_tokens: 100, completion_tokens: 20, ...fields,
});

export const FIXTURES = {
  // A two-step /research/stream run: one search, then the answer.
  researchEvents: [
    { type: 'step_start', step: 1, final: false },
    { type: 'action', step: 1, thought: 'I should look for the launch plan.', tool: 'search_documents', args: { query: 'launch date' } },
    { type: 'step_done', step: researchStep(1, {
      thought: 'I should look for the launch plan.', tool: 'search_documents', args: { query: 'launch date' },
      observation: 'search_documents results:\n\n[1] source: plan.md (chunk 0)\nLaunch is planned for March.',
    }) },
    { type: 'step_start', step: 2, final: false },
    { type: 'action', step: 2, thought: 'The plan says March.', tool: null, args: {} },
    { type: 'step_done', step: researchStep(2, { thought: 'The plan says March.' }) },
    {
      type: 'done', answer: 'The launch is planned for March [1].', stop_reason: 'answered',
      citations: [{ ref: 1, source: 'plan.md', chunk_index: 0 }],
      steps: [], prompt_tokens: 200, completion_tokens: 40, total_tokens: 240, cost_usd: null,
    },
  ],

  project: { id: 'proj-1', name: 'Test Project', created_at: '2026-01-01T00:00:00' },
  project2: { id: 'proj-2', name: 'Another Project', created_at: '2026-01-02T00:00:00' },

  chatReply: {
    reply: 'Based on the documentation, the answer is yes.',
    citations: [{ ref: 1, source: 'source:DOC-1', chunk_index: 0, text: 'We decided to ship on Friday.' }],
    session_id: 'default',
  },

  chatReplyNoCitations: {
    reply: 'I have no relevant sources for that question.',
    citations: [],
    session_id: 'default',
  },

  sources: [{ source: 'https://example.com/doc', chunks: 4 }],

  ingestUrl: { chunks: 4, source: 'https://example.com/doc' },

  briefing: {
    summary: 'Project is on track.',
    open_actions: [],
    recent_decisions: [],
    active_risks: [],
    generated_at: '2026-01-01T00:00:00',
  },

  standup: {
    summary: 'On track.',
    done: ['Deployed v1'],
    today: ['Fix tests'],
    blockers: [],
    generated_at: '2026-01-01T00:00:00',
  },
};

// ─── Route dispatcher ─────────────────────────────────────────────────────────

/**
 * Register Playwright route intercepts for all /api/** calls.
 *
 * @param {import('@playwright/test').Page} page
 * @param {Object} overrides  Per-endpoint response overrides keyed by name:
 *   { projects, chat, sources, ingestUrl,
 *     decisions, risks, briefing, standup }
 *   Each value replaces the entire default response body for that endpoint.
 */
// A chat turn that the first search (step 0) was enough for.
const chatEvents = ({ reply, citations }) => [
  { type: 'step_start', step: 0, final: false },
  { type: 'action', step: 0, thought: '', tool: 'search_documents', args: { query: 'the message' } },
  { type: 'step_done', step: researchStep(0, { tool: 'search_documents', args: { query: 'the message' } }) },
  { type: 'step_start', step: 1, final: false },
  { type: 'action', step: 1, thought: 'The notes say it.', tool: null, args: {} },
  { type: 'step_done', step: researchStep(1, { thought: 'The notes say it.' }) },
  { type: 'done', reply, citations, stop_reason: 'answered', total_tokens: 120, cost_usd: null },
];

export async function mockApi(page, overrides = {}) {
  // Clear localStorage before each test so project selection doesn't bleed.
  // Mark onboarding as done: on a first visit the setup wizard opens over the
  // whole app and swallows every click.
  await page.addInitScript(() => {
    localStorage.clear();
    localStorage.setItem('onboardingStatus', 'completed');
  });

  await page.route('**/api/**', async (route) => {
    const url = new URL(route.request().url());
    const method = route.request().method();
    // Strip the /api prefix that the Vite proxy adds.
    const path = url.pathname.replace(/^\/api/, '');

    const respond = (body, status = 200) =>
      route.fulfill({ status, contentType: 'application/json', body: JSON.stringify(body) });

    // ── Projects ─────────────────────────────────────────────────────────────
    if (method === 'GET' && path === '/projects') {
      return respond(overrides.projects ?? [FIXTURES.project]);
    }
    if (method === 'POST' && path === '/projects') {
      // Echo back a project shaped from the request body.
      const body = route.request().postDataJSON() ?? {};
      return respond(overrides.createProject ?? { ...FIXTURES.project, name: body.name || 'New Project' });
    }
    if (method === 'PATCH' && /^\/projects\/[^/]+$/.test(path)) {
      return respond(overrides.patchProject ?? FIXTURES.project);
    }
    if (method === 'DELETE' && /^\/projects\/[^/]+$/.test(path)) {
      return respond(overrides.deleteProject ?? {});
    }

    // ── Chat ─────────────────────────────────────────────────────────────────
    if (method === 'POST' && (path === '/chat/stream' || path === '/research/stream')) {
      // Newline-delimited JSON, one agent event per line.  Fulfilled in one
      // go: the dashboard parses it exactly as it would a live stream.
      const events = path === '/chat/stream'
        ? overrides.chatEvents ?? chatEvents(overrides.chat ?? FIXTURES.chatReply)
        : overrides.researchEvents ?? FIXTURES.researchEvents;
      return route.fulfill({
        status: 200,
        contentType: 'application/x-ndjson',
        body: events.map(e => JSON.stringify(e)).join('\n') + '\n',
      });
    }
    if (method === 'GET' && /\/history$/.test(path)) {
      return respond(overrides.history ?? []);
    }

    // ── Source check ─────────────────────────────────────────────────────────
    if (method === 'GET' && path === '/source-check') {
      return respond({ enabled: overrides.sourceCheck !== undefined });
    }
    if (method === 'POST' && /\/source-check$/.test(path)) {
      return respond(overrides.sourceCheck);
    }

    // ── Sources / ingest ─────────────────────────────────────────────────────
    if (method === 'GET' && /\/sources$/.test(path)) {
      return respond(overrides.sources ?? FIXTURES.sources);
    }
    if (method === 'POST' && /\/ingest\/url$/.test(path)) {
      return respond(overrides.ingestUrl ?? FIXTURES.ingestUrl);
    }
    if (method === 'POST' && /\/ingest\/file$/.test(path)) {
      return respond(overrides.ingestFile ?? FIXTURES.ingestUrl);
    }
    if (method === 'POST' && /\/ingest\/transcript$/.test(path)) {
      return respond(overrides.ingestTranscript ?? { chunks: 2, decisions: 1, action_items: 0, risks: 0 });
    }
    if (method === 'POST' && path === '/ingest') {
      return respond(overrides.ingest ?? FIXTURES.ingestUrl);
    }

    if (method === 'GET' && /\/connections\/notion$/.test(path)) {
      return respond(overrides.notion ?? { state: 'not_connected', workspace: null });
    }

    // ── Studio data ───────────────────────────────────────────────────────────
    if (method === 'GET' && /\/decisions$/.test(path)) {
      return respond(overrides.decisions ?? []);
    }
    if (method === 'GET' && /\/risks$/.test(path)) {
      return respond(overrides.risks ?? []);
    }
    if (method === 'GET' && /\/action-items$/.test(path)) {
      return respond(overrides.actionItems ?? []);
    }
    if (method === 'GET' && /\/briefing$/.test(path)) {
      return respond(overrides.briefing ?? FIXTURES.briefing);
    }
    if (method === 'GET' && /\/standup$/.test(path)) {
      return respond(overrides.standup ?? FIXTURES.standup);
    }
    if (method === 'GET' && path === '/memory/search') {
      return respond(overrides.memorySearch ?? { results: [] });
    }

    // Fall-through: unexpected calls get a clear 404.
    console.warn(`[mock] unhandled: ${method} ${path}`);
    return route.fulfill({ status: 404, body: '{"detail":"not mocked"}' });
  });
}
