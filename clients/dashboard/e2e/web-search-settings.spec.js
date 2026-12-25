// e2e/web-search-settings.spec.js — Settings > Web search: pick, save, test.

import { test, expect } from '@playwright/test';
import { mockApi } from './mocks.js';

// A small stand-in for chat-agent's settings endpoints that remembers writes.
async function mockSearchSettings(page, testResult) {
  const values = { SEARCH_PROVIDER: 'searxng', SEARXNG_BASE_URL: 'http://localhost:8085', EXA_API_KEY: '' };
  await page.route('**/api/config/env', (route) => route.fulfill({
    json: {
      vars: Object.entries(values).map(([key, value]) => {
        const secret = key.endsWith('_KEY');
        return { key, secret, configured: value !== '', hint: secret ? value && '…1234' : value };
      }),
    },
  }));
  await page.route('**/api/config/env/*', (route) => {
    values[new URL(route.request().url()).pathname.split('/').pop()] = route.request().postDataJSON().value;
    return route.fulfill({ json: { ok: true, live: true } });
  });
  await page.route('**/api/config/web-search/test', (route) => route.fulfill({ json: testResult }));
  return values;
}

async function openWebSearchSettings(page) {
  await page.goto('/');
  await page.getByTestId('open-settings').click();
  await page.getByTestId('settings-tab-web-search').click();
}

test('switch to an engine with an API key, then test it', async ({ page }) => {
  await mockApi(page);
  const values = await mockSearchSettings(page, { ok: true, message: 'Exa works. First result: T' });
  await openWebSearchSettings(page);

  await expect(page.getByTestId('settings-search-searxng')).toContainText('Active');
  await expect(page.getByLabel('Address')).toHaveValue('http://localhost:8085');

  await page.getByTestId('settings-search-exa').click();
  const save = page.getByRole('button', { name: 'Save & use this engine' });
  const runTest = page.getByRole('button', { name: 'Test search' });
  await expect(runTest).toBeDisabled(); // it would test the old engine

  await save.click();
  await expect(page.getByRole('status')).toContainText('API key is required');
  expect(values.SEARCH_PROVIDER).toBe('searxng');

  await page.getByLabel('API key').fill('xxxxxxxx1234');
  await save.click();
  await expect(page.getByTestId('settings-search-exa')).toContainText('Active');
  await expect(page.getByLabel('API key')).toHaveValue('');
  await expect(page.getByText('Configured — …1234')).toBeVisible();
  expect(values).toMatchObject({ SEARCH_PROVIDER: 'exa', EXA_API_KEY: 'xxxxxxxx1234' });

  await runTest.click();
  await expect(page.getByRole('status')).toContainText('Exa works');
});

test('a failed test shows the reason', async ({ page }) => {
  await mockApi(page);
  await mockSearchSettings(page, { ok: false, message: 'SearXNG: request failed: ConnectError' });
  await openWebSearchSettings(page);

  await page.getByRole('button', { name: 'Test search' }).click();
  await expect(page.getByRole('status')).toContainText('SearXNG: request failed');
});
