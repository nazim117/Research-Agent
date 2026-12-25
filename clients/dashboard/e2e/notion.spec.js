// e2e/notion.spec.js: Notion as a source: connect it, turn it on, see its pages cited.

import { test, expect } from '@playwright/test';
import { mockApi, FIXTURES } from './mocks.js';

const PAGE = 'https://app.notion.com/p/4413abf4735781b4b3f9d7a383f94978';

// A small stand-in for chat-agent's Notion routes that remembers what was done.
async function mockNotion(page, start) {
  const server = { state: 'not_connected', enabled: false, ...start };
  await page.route('**/api/connections/notion', (route) => {
    if (route.request().method() === 'DELETE') Object.assign(server, { state: 'not_connected', enabled: false });
    return route.fulfill({ json: { state: server.state, workspace: server.state === 'connected' ? "Ana's Notion" : null } });
  });
  await page.route('**/api/connections/notion/connect', (route) =>
    route.fulfill({ json: { url: 'https://notion.test/approve' } }));
  await page.route('**/api/projects/*/connections/notion', (route) => {
    if (route.request().method() === 'PATCH') server.enabled = route.request().postDataJSON().enabled;
    return route.fulfill({ json: { enabled: server.enabled, state: server.state } });
  });
  await page.context().route('https://notion.test/**', (route) =>
    route.fulfill({ contentType: 'text/html', body: '<title>Approve</title>' }));
  return server;
}

async function openProject(page) {
  await page.goto('/');
  const select = page.getByTestId('project-select');
  await expect(select).toContainText(FIXTURES.project.name);
  await select.selectOption(FIXTURES.project.id);
}

test('connect Notion, turn it on for the project, then disconnect', async ({ page }) => {
  await mockApi(page);
  const server = await mockNotion(page);
  await openProject(page);

  const source = page.getByTestId('notion-source');
  const toggle = page.getByLabel('Use Notion in this project');
  await expect(toggle).toBeDisabled();
  await source.getByRole('button', { name: 'Connect' }).click();
  await expect(page.getByTestId('settings-tab-notion')).toHaveClass(/current/);
  await expect(page.getByRole('status')).toContainText('Not connected');

  const opened = page.waitForEvent('popup');
  await page.getByRole('button', { name: 'Connect Notion' }).click();
  await expect(await opened).toHaveURL('https://notion.test/approve');
  await expect(page.getByRole('status')).toContainText('Approve it in the tab');

  server.state = 'connected';
  await page.evaluate(() => window.dispatchEvent(new Event('focus')));
  await expect(page.getByRole('status')).toContainText("Connected to Ana's Notion");

  // The project can be turned on right there, and off and on in Sources.
  const inSettings = page.getByLabel(`Use Notion in “${FIXTURES.project.name}”`);
  await expect(inSettings).not.toBeChecked();
  await inSettings.click();
  await expect(inSettings).toBeChecked();
  expect(server.enabled).toBe(true);
  await page.getByTestId('settings-close').click();
  await expect(toggle).toBeChecked();
  await toggle.click();
  await expect(source).toContainText('off, tick to use');
  expect(server.enabled).toBe(false);

  await toggle.click();
  await expect(toggle).toBeChecked();
  expect(server.enabled).toBe(true);
  await expect(source).toContainText('whole workspace');

  await page.getByTestId('open-settings').click();
  page.once('dialog', (dialog) => dialog.accept());
  await page.getByRole('button', { name: 'Disconnect' }).click();
  await expect(page.getByRole('status')).toContainText('Not connected');
});

test('a connection that stopped working says so', async ({ page }) => {
  await mockApi(page);
  await mockNotion(page, { state: 'expired', enabled: true });
  await openProject(page);
  await page.getByTestId('notion-source').getByRole('button', { name: 'Connect again' }).click();
  await expect(page.getByRole('status')).toContainText('no longer accepts');
  await expect(page.getByRole('button', { name: 'Connect Notion' })).toBeEnabled();
});

test('a Notion citation shows the title and links to the page', async ({ page }) => {
  await mockApi(page, {
    chat: {
      reply: 'The launch is on 14 March [1].',
      citations: [{ ref: 1, source: PAGE, chunk_index: 0, text: 'Launch plan (last edited 2026-12-25)\nThe launch is on 14 March.' }],
    },
  });
  await mockNotion(page, { state: 'connected', enabled: true });
  await openProject(page);
  await page.getByTestId('chat-input').fill('When is the launch?');
  await page.keyboard.press('Enter');

  await page.getByText('Sources (1)').last().click();
  await expect(page.getByTestId('citation-item')).toContainText('[1] Launch plan (last edited 2026-12-25) · Notion');
  await page.getByTestId('citation-ref').click();
  const dialog = page.getByTestId('passage-dialog');
  await expect(dialog).toContainText('Notion page');
  await expect(dialog.getByRole('link')).toHaveAttribute('href', PAGE);
});
