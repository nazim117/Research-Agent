// e2e/chat.spec.js — chat send, reply rendering, and citation display.
//
// All /api calls are intercepted by mocks.js.  No real backend needed.

import { test, expect } from '@playwright/test';
import { mockApi, FIXTURES } from './mocks.js';

test.describe('chat flow', () => {

  test.beforeEach(async ({ page }) => {
    await mockApi(page);
    await page.goto('/');
    // activeId starts null (localStorage cleared). Must select project explicitly
    // so ChatPane renders the input (it shows a placeholder when projectId is null).
    const select = page.getByTestId('project-select');
    await expect(select).toContainText(FIXTURES.project.name);
    await select.selectOption(FIXTURES.project.id);
    await expect(page.getByTestId('chat-input')).toBeVisible();
  });

  test('send a message and see the reply', async ({ page }) => {
    const input = page.getByTestId('chat-input');
    await input.fill('What is the status?');

    // Enter key sends the message (matches the onKeyDown handler in ChatPane).
    await input.press('Enter');

    // The assistant reply should appear.
    const message = page.getByTestId('chat-message').last();
    await expect(message).toContainText(FIXTURES.chatReply.reply);
  });

  test('send button triggers a message', async ({ page }) => {
    const input = page.getByTestId('chat-input');
    await input.fill('Tell me about KAN-1');
    await page.getByTestId('chat-send').click();

    await expect(page.getByTestId('chat-message').last()).toContainText(FIXTURES.chatReply.reply);
  });

  test('reply with citations shows sources panel', async ({ page }) => {
    // Default mock returns one citation: source:DOC-1
    const input = page.getByTestId('chat-input');
    await input.fill('What did we decide?');
    await input.press('Enter');

    // Citations panel should be present.
    const citations = page.getByTestId('citations').last();
    await expect(citations).toBeVisible();
    await expect(citations).toContainText('Sources (1)');

    // Expand the panel.
    await citations.click();
    const item = page.getByTestId('citation-item').last();
    await expect(item).toContainText('[1] source:DOC-1');
    await expect(item).toContainText('chunk 0');
  });

  test('reply with no citations shows no sources panel', async ({ page }) => {
    await mockApi(page, { chat: FIXTURES.chatReplyNoCitations });
    await page.goto('/');
    const select = page.getByTestId('project-select');
    await expect(select).toContainText(FIXTURES.project.name);
    await select.selectOption(FIXTURES.project.id);
    await expect(page.getByTestId('chat-input')).toBeVisible();

    const input = page.getByTestId('chat-input');
    await input.fill('Something unrelated');
    await input.press('Enter');

    await expect(page.getByTestId('chat-message').last()).toBeVisible();
    // No citations panel should exist on this message.
    const citationsCount = await page.getByTestId('citations').count();
    expect(citationsCount).toBe(0);
  });

  test('multiple messages accumulate in the thread', async ({ page }) => {
    const input = page.getByTestId('chat-input');

    await input.fill('First question');
    await input.press('Enter');
    await page.getByTestId('chat-message').last().waitFor();

    await input.fill('Second question');
    await input.press('Enter');
    // Wait for exactly 2 messages — `.last().waitFor()` would resolve immediately
    // because the first message is already visible.
    await expect(page.getByTestId('chat-message')).toHaveCount(2);

    // Two assistant messages should be present.
    const messages = await page.getByTestId('chat-message').all();
    expect(messages.length).toBe(2);
  });

});

test.describe('citation passages', () => {

  const citations = [
    { ref: 1, source: 'notes.md', chunk_index: 4, text: 'Decision: extend the cookie TTL to 24h.\nOwner: Alex.' },
    { ref: 2, source: 'https://example.com/auth', chunk_index: 0, text: 'Auth lib 2.1\nFixes cookie expiry.' },
  ];

  async function openChat(page, overrides) {
    await mockApi(page, overrides);
    await page.goto('/');
    const select = page.getByTestId('project-select');
    await expect(select).toContainText(FIXTURES.project.name);
    await select.selectOption(FIXTURES.project.id);
    await expect(page.getByTestId('chat-input')).toBeVisible();
  }

  async function ask(page, reply) {
    await openChat(page, { chat: { reply, citations } });
    await page.getByTestId('chat-input').fill('question');
    await page.getByTestId('chat-send').click();
    return page.getByTestId('chat-message').last();
  }

  test('clicking a marker shows its passage, Escape closes it', async ({ page }) => {
    const message = await ask(page, 'We extended the TTL [1]. A fix shipped upstream [2].');
    const marker = message.getByTestId('citation-ref').first();
    await marker.click();

    const dialog = page.getByTestId('passage-dialog');
    await expect(dialog).toContainText('[1] notes.md');
    await expect(dialog).toContainText('Chunk 4');
    await expect(page.getByTestId('passage-text')).toHaveText(citations[0].text);

    await page.keyboard.press('Escape');
    await expect(dialog).toHaveCount(0);
    await expect(marker).toBeFocused();
  });

  test('a web citation shows its snippet and links to the page', async ({ page }) => {
    const message = await ask(page, 'A fix shipped upstream [2].');
    await message.getByTestId('citation-ref').click();
    const dialog = page.getByTestId('passage-dialog');
    await expect(dialog).toContainText('Fixes cookie expiry.');
    await expect(dialog.getByRole('link')).toHaveAttribute('href', 'https://example.com/auth');

    await dialog.getByRole('button', { name: 'Close passage' }).click();
    await expect(dialog).toHaveCount(0);
  });

  test('the sources list opens passages, clicking outside closes', async ({ page }) => {
    const message = await ask(page, 'No markers in this one.');
    await message.getByText('Sources (2)').click();
    await message.getByRole('button', { name: '[1] notes.md' }).click();
    await expect(page.getByTestId('passage-text')).toHaveText(citations[0].text);

    await page.mouse.click(5, 5);
    await expect(page.getByTestId('passage-dialog')).toHaveCount(0);
  });

  test('only markers with a source behind them become buttons', async ({ page }) => {
    const message = await ask(page, 'Both [1, 2], in **bold [1]**, unknown [9], code `items[1]`, [1](https://example.com).');
    await expect(message.getByTestId('citation-ref')).toHaveText(['1', '2', '1']);
    await expect(message).toContainText('unknown [9]');
    await expect(message.locator('code')).toHaveText('items[1]');
  });

  test('a table is shown as a table, with its citations', async ({ page }) => {
    // The table follows its intro without an empty line, as models write it.
    const message = await ask(page, 'Here it is.\n| Product | Licence |\n|---|---|\n| Ant | MIT [1][2] |\n| Bee | BSD [1], ~5 or ~10 |\nDone [2].');
    await expect(message.getByRole('columnheader')).toHaveText(['Product', 'Licence']);
    await expect(message.getByRole('row')).toHaveCount(3);
    await expect(message.getByRole('row').nth(2)).toContainText('~5 or ~10');
    // Text right below the table is not one more row.
    await expect(message.getByRole('paragraph').last()).toHaveText('Done 2.');
    await message.getByRole('cell').nth(1).getByTestId('citation-ref').first().click();
    await expect(page.getByTestId('passage-text')).toHaveText(citations[0].text);
  });

  test('markers still work when the model adds its own reference list', async ({ page }) => {
    const message = await ask(page, 'Extended the TTL [1].\n\n[1]: notes.md');
    await message.getByTestId('citation-ref').click();
    await expect(page.getByTestId('passage-text')).toHaveText(citations[0].text);
  });

  test('passages are still there after a reload', async ({ page }) => {
    await openChat(page, { history: [
      { role: 'user', content: 'earlier question', citations: [] },
      { role: 'assistant', content: 'Earlier answer [1].', citations },
    ] });
    await page.getByTestId('chat-message').getByTestId('citation-ref').click();
    await expect(page.getByTestId('passage-text')).toHaveText(citations[0].text);
  });

});
