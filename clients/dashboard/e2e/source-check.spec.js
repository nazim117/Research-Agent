// e2e/source-check.spec.js — the "Check sources" button under a reply.

import { test, expect } from '@playwright/test';
import { mockApi, FIXTURES } from './mocks.js';

async function ask(page, overrides) {
  await mockApi(page, overrides);
  await page.goto('/');
  await page.getByTestId('project-select').selectOption(FIXTURES.project.id);
  await page.getByTestId('chat-input').fill('When do we ship?');
  await page.getByTestId('chat-input').press('Enter');
  await expect(page.getByTestId('chat-message')).toContainText(overrides.chat?.reply ?? FIXTURES.chatReply.reply);
}

const claim = (text, found = 'sources') => ({ claim: text, found });

test('claims that are not in the sources are listed', async ({ page }) => {
  await ask(page, { sourceCheck: { checked: true, reason: '', claims: [claim('It ships Friday'), claim('It ships at noon', 'nowhere'), claim('You are on the web team', 'conversation')] } });
  const sent = page.waitForRequest(r => r.method() === 'POST' && r.url().endsWith('/source-check'));
  await page.getByTestId('source-check-button').click();
  const body = (await sent).postDataJSON();
  expect(body.answer).toBe(FIXTURES.chatReply.reply);
  expect(body.citations).toEqual(FIXTURES.chatReply.citations);
  expect(body.earlier).toEqual([{ role: 'user', content: 'When do we ship?' }]);

  const result = page.getByTestId('source-check-result');
  await expect(result).toContainText('1 of 3 claims not found in the sources');
  await expect(result.getByRole('listitem')).toHaveText(['It ships at noon', 'You are on the web team']);
  await expect(result).toContainText('1 of 3 claims only said earlier in this chat');
  await expect(result).not.toContainText('It ships Friday');
});

test('a reply that holds up says so', async ({ page }) => {
  await ask(page, { sourceCheck: { checked: true, reason: '', claims: [claim('a'), claim('b')] } });
  await page.getByTestId('source-check-button').click();
  await expect(page.getByTestId('source-check-result')).toContainText('All 2 claims were found in the sources.');
});

test('a check that could not be done gives the reason and can be retried', async ({ page }) => {
  await ask(page, { sourceCheck: { checked: false, reason: "Ollama isn't running.", claims: [] } });
  await page.getByTestId('source-check-button').click();
  const result = page.getByTestId('source-check-result');
  await expect(result).toContainText("Couldn't check this answer. Ollama isn't running.");
  const again = page.waitForRequest(r => r.method() === 'POST' && r.url().endsWith('/source-check'));
  await result.getByRole('button', { name: 'Try again' }).click();
  await again;
});

test('no button without a model for it, or without sources', async ({ page }) => {
  await ask(page, {});
  await expect(page.getByTestId('citations')).toBeVisible();
  await expect(page.getByTestId('source-check-button')).toHaveCount(0);

  await page.unrouteAll();
  await ask(page, { chat: FIXTURES.chatReplyNoCitations, sourceCheck: { checked: true, reason: '', claims: [] } });
  await expect(page.getByTestId('source-check-button')).toHaveCount(0);
});
