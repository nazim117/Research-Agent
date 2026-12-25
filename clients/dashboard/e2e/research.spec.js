// e2e/research.spec.js — research mode: the agent's steps and its answer.
//
// /api/research/stream is mocked in mocks.js with a two-step run.

import { test, expect } from '@playwright/test';
import { mockApi, FIXTURES } from './mocks.js';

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

  test('research is the only search button', async ({ page }) => {
    const area = page.locator('.chat-input-area');
    await expect(area.getByRole('button', { name: 'Research' })).toBeVisible();
    await expect(area.getByRole('button', { name: 'Web search' })).toHaveCount(0);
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

  test('without research mode, messages still go to /chat', async ({ page }) => {
    await page.getByTestId('chat-input').fill('What is the status?');
    await page.getByTestId('chat-input').press('Enter');
    await expect(page.getByTestId('chat-message').last()).toContainText(FIXTURES.chatReply.reply);
    await expect(page.getByTestId('agent-trace')).toHaveCount(0);
  });
});
