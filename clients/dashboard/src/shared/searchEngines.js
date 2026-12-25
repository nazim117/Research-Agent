// The web search engines chat-agent supports (services/chat-agent/web_tools.py).
// Each needs one setting: `field` is its env var, `secret` marks an API key.
export const SEARCH_ENGINES = [
  {
    id: 'searxng',
    label: 'SearXNG',
    description: 'Free and self-hosted: it runs next to this app and asks several search engines '
      + 'for you. No account needed, but those engines sometimes block it.',
    field: 'SEARXNG_BASE_URL',
    fieldLabel: 'Address',
    placeholder: 'http://localhost:8085',
  },
  {
    id: 'exa',
    label: 'Exa',
    description: 'A paid search service built for AI apps. It returns longer excerpts. '
      + 'Your search queries go to Exa.',
    field: 'EXA_API_KEY',
    fieldLabel: 'API key',
    secret: true,
    keyUrl: 'https://dashboard.exa.ai/api-keys',
  },
  {
    id: 'brave',
    label: 'Brave',
    description: 'A paid search service with its own index of the web. '
      + 'Your search queries go to Brave.',
    field: 'BRAVE_SEARCH_API_KEY',
    fieldLabel: 'API key',
    secret: true,
    keyUrl: 'https://api-dashboard.search.brave.com/',
  },
];
