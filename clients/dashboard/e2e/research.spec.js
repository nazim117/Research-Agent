// e2e/research.spec.js — research mode: the agent's steps and its answer.
//
// /api/research/stream is mocked in mocks.js with a two-step run.

import { test, expect } from '@playwright/test';
import { mockApi, FIXTURES } from './mocks.js';

// A stream that never ends by itself: Playwright's mocks can't do that.
const neverEnding = (page, path, events) => page.evaluate(([path, events]) => {
  const real = window.fetch;
  window.fetch = (url, opts) => {
    if (!String(url).endsWith(path)) return real(url, opts);
    const body = new ReadableStream({
      start(c) {
        c.enqueue(new TextEncoder().encode(events.map(e => JSON.stringify(e)).join('\n') + '\n'));
        opts.signal.addEventListener('abort', () => { window.streamAborted = true; c.error(opts.signal.reason); });
      },
    });
    return Promise.resolve(new Response(body));
  };
}, [path, events]);

test.describe('research mode', () => {

  test.beforeEach(async ({ page }) => {
    await mockApi(page);
    await page.goto('/');
    const select = page.getByTestId('project-select');
    await expect(select).toContainText(FIXTURES.project.name);
    await select.selectOption(FIXTURES.project.id);
    await expect(page.getByTestId('chat-input')).toBeVisible();
  });

  test('shows the agent trace, then the answer with citations', async ({ page }) => {
    let sent = null;
    page.on('request', r => { if (r.url().endsWith('/api/research/stream')) sent = r.postDataJSON(); });

    const toggle = page.getByTestId('chat-research-toggle');
    await toggle.click();
    await expect(toggle).toHaveAttribute('aria-pressed', 'true');

    await page.getByTestId('chat-input').fill('When do we launch?');
    await page.getByTestId('chat-input').press('Enter');

    const message = page.getByTestId('chat-message').last();
    // The [1] marker is shown as a button labelled 1.
    await expect(message).toContainText('The launch is planned for March 1.');
    expect(sent.web_search, 'research always includes the web').toBe(true);
    expect(sent.session_id, 'so that the turn is saved').toBe('default');

    // Once answered, the trace folds into a one-line summary.
    const summary = message.getByTestId('agent-trace-summary');
    await expect(summary).toContainText('Researched in 2 steps · 1 search · 240 tokens');
    await expect(message.getByTestId('agent-step')).toHaveCount(0);

    // Expanding it shows each step's thought and tool call.
    await summary.click();
    await expect(message.getByTestId('agent-step')).toHaveCount(2);
    await expect(message.getByTestId('agent-thought').first()).toHaveText('I should look for the launch plan.');
    await expect(message.getByTestId('agent-tool')).toContainText('search_documents');
    await expect(message.getByTestId('agent-tool')).toContainText('launch date');

    await expect(message.getByTestId('citations')).toContainText('Sources (1)');
  });

  test('shows what the model thought, only for steps that have it', async ({ page }) => {
    const events = structuredClone(FIXTURES.researchEvents);
    events.find(e => e.type === 'step_done').step.thinking = 'The user wants a date. I should search.';
    await mockApi(page, { researchEvents: events });
    await page.getByTestId('chat-research-toggle').click();
    await page.getByTestId('chat-input').fill('When do we launch?');
    await page.getByTestId('chat-input').press('Enter');

    const message = page.getByTestId('chat-message').last();
    await message.getByTestId('agent-trace-summary').click();
    await expect(message.getByTestId('agent-step')).toHaveCount(2);
    const thinking = message.getByTestId('agent-thinking');
    await expect(thinking).toHaveCount(1);
    await expect(thinking.locator('pre')).toBeHidden();
    await thinking.locator('summary').click();
    await expect(thinking.locator('pre')).toHaveText('The user wants a date. I should search.');
  });

  test('a stopped run says why', async ({ page }) => {
    await mockApi(page, { researchEvents: [
      { type: 'step_start', step: 1, final: true },
      { type: 'step_done', step: { step: 1, thought: '', tool: null, args: {}, observation: '',
        error: 'LLM error 504: slow', prompt_tokens: 0, completion_tokens: 0 } },
      { type: 'done', answer: '', stop_reason: 'llm_error', citations: [], steps: [],
        prompt_tokens: 0, completion_tokens: 0, total_tokens: 0, cost_usd: null },
    ] });
    await page.getByTestId('chat-research-toggle').click();
    await page.getByTestId('chat-input').fill('Anything?');
    await page.getByTestId('chat-input').press('Enter');

    const message = page.getByTestId('chat-message').last();
    await expect(message).toContainText('I stopped before finding an answer.');
    await expect(message.getByTestId('agent-trace-summary')).toContainText('stopped: the model call failed');
  });

  test('Web Search is the only search button', async ({ page }) => {
    const area = page.locator('.chat-input-area');
    await expect(area.getByRole('button', { name: 'Web Search' })).toBeVisible();
    await expect(area.getByRole('button', { name: 'Research' })).toHaveCount(0);
  });

  test('an opened page is shown by its address and is not counted as a search', async ({ page }) => {
    const step = (n, tool, args) => [
      { type: 'step_start', step: n, final: false },
      { type: 'action', step: n, thought: '', tool, args },
      { type: 'step_done', step: { step: n, thought: '', tool, args, observation: '', error: null,
        prompt_tokens: 1, completion_tokens: 1 } },
    ];
    await mockApi(page, { researchEvents: [
      ...step(1, 'web_search', { query: 'launch' }),
      ...step(2, 'read_page', { url: 'https://example.com/launch' }),
      { type: 'done', answer: 'In March.', stop_reason: 'answered', citations: [], steps: [],
        prompt_tokens: 2, completion_tokens: 2, total_tokens: 4, cost_usd: null },
    ] });
    await page.getByTestId('chat-research-toggle').click();
    await page.getByTestId('chat-input').fill('When?');
    await page.getByTestId('chat-input').press('Enter');

    const summary = page.getByTestId('agent-trace-summary').last();
    await expect(summary).toContainText('2 steps · 1 search ·');
    await summary.click();
    await expect(page.getByTestId('agent-tool').last()).toContainText('https://example.com/launch');
  });

  const answered = { type: 'done', answer: 'All four.', stop_reason: 'answered', citations: [], steps: [],
    prompt_tokens: 9, completion_tokens: 1, total_tokens: 10, cost_usd: null };
  const split = [
    { type: 'step_start', step: 1, final: false },
    { type: 'action', step: 1, thought: 'Two things.', tool: 'research_parts', args: { questions: ['What is Ant?', 'What is Bee?'] } },
    { type: 'parts', questions: ['What is Ant?', 'What is Bee?'] },
    { type: 'step_start', step: 1, final: false, part: 1 },
    { type: 'action', step: 1, thought: '', tool: 'web_search', args: { query: 'bee facts' }, part: 1 },
    { type: 'step_done', part: 1, step: { step: 1, thought: '', tool: 'web_search', args: { query: 'bee facts' },
      observation: '', error: null, prompt_tokens: 90, completion_tokens: 10, parts: [] } },
  ];

  test('a question that is split up shows each part with its own steps', async ({ page }) => {
    await mockApi(page, { researchEvents: [
      ...split,
      { type: 'part_done', part: 0, error: 'stopped early (budget)' },
      { type: 'part_done', part: 1, error: null },
      { type: 'step_done', step: { step: 1, thought: 'Two things.', tool: 'research_parts', args: {}, observation: '',
        error: null, prompt_tokens: 1, completion_tokens: 1, parts: [] } },
      answered,
    ] });
    await page.getByTestId('chat-research-toggle').click();
    await page.getByTestId('chat-input').fill('Compare them');
    await page.getByTestId('chat-input').press('Enter');

    const summary = page.getByTestId('agent-trace-summary').last();
    await expect(summary).toContainText('Researched in 2 steps · 2 researchers · 1 search · 10 tokens');
    await summary.click();
    const parts = page.getByTestId('agent-part');
    await expect(parts).toHaveCount(2);
    await expect(parts.first()).toContainText('stopped early (budget)');
    await parts.last().getByText('What is Bee?').click();
    await expect(parts.last().getByTestId('agent-tool')).toContainText('bee facts');
  });

  test('Send becomes Stop while the agent works and the box is empty', async ({ page }) => {
    await neverEnding(page, '/research/stream', split);
    const input = page.getByTestId('chat-input');
    const stop = page.getByTestId('chat-stop');
    await expect(stop).toHaveCount(0);
    await page.getByTestId('chat-research-toggle').click();
    await input.fill('Compare them');
    await input.press('Enter');

    await expect(stop).toBeVisible();
    await expect(page.getByTestId('agent-part').last()).toContainText('bee facts');

    // With a next message in the box it is a Send button, which has to wait.
    await input.fill('Next question');
    await expect(stop).toHaveCount(0);
    await expect(page.getByTestId('chat-send')).toBeDisabled();
    await input.fill('');

    await stop.click();
    const message = page.getByTestId('chat-message').last();
    await expect(message).toContainText('You stopped this search.');
    await expect(message.getByTestId('agent-trace-summary')).toContainText('Stopped after 2 steps · 2 researchers · 1 search · 100 tokens');
    await expect(message.locator('.spin')).toHaveCount(0);
    expect(await page.evaluate(() => window.streamAborted)).toBe(true);
    await expect(page.getByTestId('chat-send')).toBeVisible();
  });

  test('without research mode, chat shows its own steps and never the web', async ({ page }) => {
    const urls = [];
    page.on('request', r => { if (r.method() === 'POST') urls.push([r.url(), r.postDataJSON()]); });
    await page.getByTestId('chat-input').fill('What is the status?');
    await page.getByTestId('chat-input').press('Enter');
    const message = page.getByTestId('chat-message').last();
    await expect(message).toContainText(FIXTURES.chatReply.reply);
    await expect(message.getByTestId('agent-trace-summary')).toContainText('Answered in 2 steps · 1 search · 120 tokens');
    expect(urls).toHaveLength(1);
    expect(urls[0][0]).toMatch(/\/api\/chat\/stream$/);
    expect(urls[0][1].web_search).toBeUndefined();
  });

  test('a normal chat answer can be stopped too', async ({ page }) => {
    await neverEnding(page, '/chat/stream', [
      { type: 'step_start', step: 0, final: false },
      { type: 'action', step: 0, thought: '', tool: 'search_documents', args: { query: 'status' } },
    ]);
    await page.getByTestId('chat-input').fill('status');
    await page.getByTestId('chat-input').press('Enter');
    await expect(page.getByTestId('agent-tool')).toContainText('status');
    await page.getByTestId('chat-stop').click();
    await expect(page.getByTestId('chat-message').last()).toContainText('You stopped this answer.');
    expect(await page.evaluate(() => window.streamAborted)).toBe(true);
  });
});
